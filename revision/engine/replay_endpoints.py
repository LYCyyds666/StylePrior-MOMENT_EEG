"""Portable runner for the three historical supplementary replay endpoints.

An exact archive is required for this protocol. Fresh fits use ordinary strict
replay. Outputs may contain individual predictions and must remain private.
"""
import contextlib
import csv
import json
from pathlib import Path


# Aggregate signatures from the sealed historical fold-0 reference receipts.
# Maxima are over ALL probabilities (not only the rows outside tolerance).
SIGNATURES = {
    'APAVA': ([1188, 2], 1, 1.4413148164749146e-05),
    'SleepEDF': ([2650, 5], 3, 0.0003929734230041504),
    'REFED': ([3055, 2], 3, 0.00011944770812988281),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def fit_record(task, folder):
    import source_engine as e
    dataset, mode, seed, fold = task
    if mode == 'adapter':
        report = json.loads((folder / 'report.json').read_bytes())
        okay = (report['status'] == 'MATCHED_ADAPTER_PASS' or
                (task == ('APAVA', 'adapter', 2025, 0) and
                 report['status'] == 'ADAPTER_APAVA_SINGLE_FOLD_PASS'))
        identity = report['dataset'], 'adapter', report['training']['seed'], report['fold']
    else:
        report = json.loads((folder / 'case_report.json').read_bytes())
        okay = report['status'] == 'FULL_SINGLE_FOLD_PASS'
        identity = report['dataset'], report['mode'], report['training']['seed'], report['fold_index_zero_based']
    require(okay and identity == task, 'Not the requested completed fit')
    checkpoint = folder / 'selected_checkpoint.pt'
    ck = report['training']['checkpoint']
    require(not checkpoint.is_symlink() and ck['path'] == checkpoint.name
            and ck['bytes'] == checkpoint.stat().st_size and ck['sha256'] == e.digest(checkpoint),
            'Checkpoint differs from recorded fit')
    return dict(task=list(task), checkpoint_record=ck)


def check_archive(root, record, folder):
    import source_engine as e
    ds, mode, seed, fold = record['task']
    require(ds in SIGNATURES and (mode, seed, fold) == ('source', 2025, 0),
            'Supplementary replay only applies to the three historical source fits')
    with (root / 'revision' / 'experiments.tsv').open(encoding='utf-8', newline='') as fp:
        matches = [r for r in csv.DictReader(fp, delimiter='\t')
                   if (r['dataset'], r['method'], int(r['seed']), int(r['fold'])) == (ds, mode, seed, fold)]
    require(len(matches) == 1, 'Expected one canonical ledger entry')
    row = matches[0]
    predictions = folder / 'test_predictions.npz'
    require(not predictions.is_symlink() and e.digest(predictions) == row['predictions_sha256']
            and record['checkpoint_record']['sha256'] == row['checkpoint_sha256']
            and record['checkpoint_record']['bytes'] == int(row['checkpoint_bytes']),
            'Supplementary replay requires the historical checkpoint and historical predictions')


def summary(p, archive, cls):
    import numpy as np
    require(p.shape == archive.shape and p.ndim == 2 and len(p) > 0 and cls.shape == (len(p),), 'shape mismatch')
    for v in (p, archive):
        require(np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
                and np.allclose(v.sum(1), 1, atol=1e-5), 'invalid probabilities')
    require(np.array_equal(archive.argmax(1), cls), 'archive classes inconsistent')
    bad = np.flatnonzero(~np.isclose(p, archive, rtol=1e-4, atol=1e-5).all(1))
    return dict(shape=list(p.shape), outside=len(bad), class_changes=int((p.argmax(1) != cls).sum()),
                bad_rows=bad.tolist(), max_abs_error=float(abs(p - archive).max()))


def history(ds, p, archive, cls):
    result = summary(p, archive, cls)
    shape, outside, maximum = SIGNATURES[ds]
    require(result['shape'] == shape and not result['class_changes'], 'historical shape/classes changed')
    if result['outside']:
        require((result['outside'], result['max_abs_error']) == (outside, maximum),
                'new historical discrepancy signature; do not admit')
    return dict(result, historical_gate='HELD' if result['outside'] else 'PASS')


def device_info(torch):
    # cuda:0 is the process's visible GPU, not necessarily nvidia-smi physical index 0.
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, 'uuid', None)
    require(uuid and str(uuid).strip(), 'Cannot identify visible GPU for independent same-device replay')
    return dict(gpu_uuid=str(uuid), gpu=props.name, torch=str(torch.__version__), cuda=torch.version.cuda)


def reference(root, record, folder, out):
    import numpy as np
    import torch
    import evaluate as ev
    import source_engine as e
    ds = record['task'][0]
    parts, _ = ev.fold_parts(root, ds, 0)
    import experiment_protocol as proto, moment_internal_baselines_multidataset as bl, preflight_helper, utils
    utils.set_all_seeds(2025)
    cfg = bl.DATASET_CFG[ds]
    data = parts['test']
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=False, num_workers=4,
                                         pin_memory=True, drop_last=False, multiprocessing_context='fork')
    model = preflight_helper.build_source(root, ds, cfg['num_subjects'], cfg['num_classes'], torch.device('cuda:0'), torch)
    ck = record['checkpoint_record']
    state = torch.load(folder / ck['path'], weights_only=True, map_location='cpu')['state_dict']
    model.load_state_dict(state, strict=True)
    require(all(torch.equal(v.detach().cpu(), state[k]) for k, v in model.state_dict().items()), 'checkpoint restore mismatch')
    proto.initialize_unseen_subject_embeddings(model, sorted(set(parts['train'].subject_ids.tolist())),
                                               sorted(set(data.subject_ids.tolist())))
    model.eval()
    probs, refs, labels = [], [], []
    with torch.no_grad():
        for x, y, s, ix in loader:
            probs.append(model.classify(x_enc=x.cuda(), subject_ids=s.cuda()).logits.softmax(1).cpu().numpy())
            labels.extend(y.tolist())
            refs.extend(zip(s.tolist(), ix.tolist()))
    p = np.concatenate(probs)
    with np.load(folder / 'test_predictions.npz', allow_pickle=False) as a:
        require(refs == list(zip(a['subject_ids'], a['sample_indices'])) == data.refs and np.array_equal(labels, a['labels']),
                'reference IDs/labels mismatch')
        comparison = history(ds, p, a['probabilities'], a['predictions'])
        np.savez_compressed(out / 'test_predictions.npz', probabilities=p, predictions=p.argmax(1), labels=a['labels'],
                            subject_ids=a['subject_ids'], sample_indices=a['sample_indices'])
    ev.save(out / 'reference.json', dict(task=record['task'], checkpoint=ck['sha256'], **device_info(torch),
                                         reference_sha256=e.digest(out / 'test_predictions.npz'), archive_comparison=comparison))


@contextlib.contextmanager
def independent_replay(record, folder, refdir, out):
    import numpy as np
    import torch
    import evaluate as ev
    import source_engine as e
    ds = record['task'][0]
    meta = ev.js(refdir / 'reference.json')
    require(meta['task'] == record['task'] and meta['checkpoint'] == record['checkpoint_record']['sha256']
            and all(meta[k] == v for k, v in device_info(torch).items())
            and meta['reference_sha256'] == e.digest(refdir / 'test_predictions.npz'), 'wrong same-device reference')
    original = ev.replay
    seen = []

    def checked(fn, data, path):
        require(path == folder and not seen, 'unexpected replay')
        p = original(fn, data, refdir)
        with np.load(folder / 'test_predictions.npz', allow_pickle=False) as a, np.load(refdir / 'test_predictions.npz', allow_pickle=False) as b:
            for key in ('labels', 'subject_ids', 'sample_indices'):
                np.testing.assert_array_equal(a[key], b[key])
            hist = history(ds, p, a['probabilities'], a['predictions'])
            prior = meta['archive_comparison']
            require(hist['historical_gate'] == prior['historical_gate'] and
                    (hist['historical_gate'] == 'PASS' or hist == prior), 'inconsistent historical discrepancies')
            cur = summary(p, b['probabilities'], b['predictions'])
            require(not cur['outside'] and not cur['class_changes'], 'independent reference mismatch')
            seen.append(dict(historical=hist, current_device=cur, reference_sha256=meta['reference_sha256'],
                             checkpoint=meta['checkpoint']))
        return p

    ev.replay = checked
    try:
        yield
        require(len(seen) == 1, 'verification did not run')
        ev.save(out / 'endpoints.json', seen[0])
    finally:
        ev.replay = original
