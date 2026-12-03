"""Single-GPU calibration zipapp. Writes only into a newly-created run directory.

This is a calibration harness, not a replacement for the production experiment
CLI. Model builders/configs and metrics are taken from hash-locked project code.
Only fold 0, split/train seed 2025, source-only, FP32, batch 32 are permitted.
"""
import argparse
import ast
import contextlib
import gc
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
import zipfile

DATASETS = ('APAVA', 'SleepEDF', 'REFED')
MODES = ('source', 'linear', 'lora', 'full')
TOTAL_LIMIT = 48 * 3600
CASE_LIMIT = 10 * 3600


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, 'item'):
        return jsonable(value.item())
    if isinstance(value, float) and not __import__('math').isfinite(value):
        return None
    return value


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(jsonable(data), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def resolve_archive_path(*candidates):
    """Resolve a real zipapp, including Linux virtual .zip/__main__.py paths."""
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).resolve()
        for possible in (path, *path.parents):
            if possible.suffix == '.zip' and possible.is_file() and zipfile.is_zipfile(possible):
                with zipfile.ZipFile(possible) as archive:
                    if '__main__.py' in archive.namelist():
                        return possible
    raise RuntimeError('Cannot resolve a real execution ZIP; no training started')


def package_path():
    # Both sys.argv[0] and __file__ may expose a virtual zip member. Never emit
    # that virtual path in tmux/worker/status commands. Resolve the actual file.
    return resolve_archive_path(__file__, sys.argv[0])


def resource_bytes(name):
    with zipfile.ZipFile(package_path()) as archive:
        return archive.read(name)


def manifest():
    return json.loads(resource_bytes('manifest.json'))


def validate_project(root, spec):
    actual = {}
    for relative, expected in spec['code_hashes'].items():
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f'Missing or symlinked locked source: {relative}')
        actual[relative] = digest(path)
        if actual[relative] != expected:
            raise RuntimeError(f'Code changed since R2 report: {relative}; stop, do not auto-overwrite')
    return actual


def capture(argv):
    result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=30, check=False)
    return {'returncode': result.returncode, 'output': result.stdout.strip()}


def configure(root):
    os.chdir(root)
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'MoE_moment'))
    sys.path.insert(0, str(root))


def lift(path, name, namespace):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def scalar_settings(root):
    names = {'epochs', 'batch_size', 'seed', 'learning_rate', 'weight_decay',
             'early_stop', 'aux_loss_weight'}
    result = {}
    for node in ast.parse((root / 'two_stage_training_multidataset.py').read_text(encoding='utf-8-sig')).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                result[name] = ast.literal_eval(node.value)
    expected = {'epochs': 30, 'batch_size': 32, 'seed': 2025, 'learning_rate': 5e-5,
                'weight_decay': 1e-5, 'early_stop': 5, 'aux_loss_weight': 0.001}
    if result != expected:
        raise RuntimeError(f'Unexpected source training settings: {result}')
    return result


def load_one_fold(root, dataset, spec, np, fold):
    """Load only selected fold; preserve original sample order without all-fold copies.

    APAVA reconstructs or reads its original cache permutation (seed42). LOSO
    datasets preserve sorted subject order and stored within-subject order.
    Full signals are checked for finiteness in bounded chunks, not sampled only.
    """
    started = time.perf_counter()
    info = spec['datasets'][dataset]
    selected = info['folds'][fold]
    assets, arrays = [], {}
    if dataset == 'APAVA':
        label_path = root / 'datasets/APAVA/Label/label.npy'
        labels = np.load(label_path, allow_pickle=False)
        paths = sorted((root / 'datasets/APAVA/Feature').glob('*.npy'))
        if len(paths) != info['subjects'] or labels.shape != (info['subjects'], 2):
            raise RuntimeError('APAVA file/label layout mismatch')
        if set(labels[:, 1].astype(int)) != set(range(1, info['subjects'] + 1)):
            raise RuntimeError('APAVA one-based subject label assumption mismatch')
        assets.append({'path': str(label_path.relative_to(root)), 'bytes': label_path.stat().st_size,
                       'sha256': digest(label_path)})
        for index, path in enumerate(paths):
            x = np.load(path, mmap_mode='r', allow_pickle=False)
            if x.ndim != 3 or x.shape[1:] != (256, 16):
                raise RuntimeError(f'APAVA shape mismatch: {path}')
            arrays[index + 1] = (x.transpose(0, 2, 1),
                                 np.full(len(x), int(labels[index, 0]), dtype=np.int64))
            assets.append({'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
                           'sha256': digest(path)})
        splits = lift(root / 'preprocessing.py', 'get_k_fold_subject_splits',
                      {'random': random})(list(set(labels[:, 1].astype(int))), k=5, random_state=2025)
        outer_train, test = splits[fold]
    else:
        folder = {'SleepEDF': 'sleepedf', 'REFED': 'refed'}[dataset]
        path = root / f'datasets/{folder}/{folder}_all.pkl'
        assets.append({'path': str(path.relative_to(root)), 'bytes': path.stat().st_size,
                       'sha256': digest(path)})
        # Only the user's existing, trusted preprocessed project pickle is loaded.
        with path.open('rb') as stream:
            raw = pickle.load(stream)
        arrays = {int(s): (np.asarray(v['X']), np.asarray(v['y'])) for s, v in raw.items()}
        test = [sorted(arrays)[fold]]
        outer_train = [s for s in sorted(arrays) if s not in test]
    if set(arrays) != set(range(1, info['subjects'] + 1)):
        raise RuntimeError('Unexpected subject IDs')
    for sid, (x, y) in arrays.items():
        if x.shape != (info['subject_counts'][str(sid)], 16, 256) or y.shape != (len(x),):
            raise RuntimeError(f'{dataset}/{sid}: count or shape mismatch')
        if not np.equal(y, y.astype(np.int64)).all() or not np.isin(y, range(5 if dataset == 'SleepEDF' else 2)).all():
            raise RuntimeError('Invalid labels')
        for first in range(0, len(x), 256):
            if not np.isfinite(x[first:first + 256]).all():
                raise RuntimeError(f'Non-finite signals: {dataset}/{sid}')
    order = np.asarray(sorted(outer_train), dtype=np.int64)
    np.random.RandomState(2025).shuffle(order)
    cut = int(len(order) * 0.75)
    train, val = sorted(order[:cut].tolist()), sorted(order[cut:].tolist())
    if {'train': train, 'val': val, 'test': sorted(test)} != {k: selected[k] for k in ('train', 'val', 'test')}:
        raise RuntimeError('Fold reconstruction does not match previous report')

    def references(subjects, shuffle_apava=False):
        refs = [(s, i) for s in sorted(subjects) for i in range(len(arrays[s][0]))]
        if shuffle_apava:
            indices = np.arange(len(refs))
            np.random.RandomState(42).shuffle(indices)
            refs = [refs[i] for i in indices]
        return refs

    outer_refs = references(outer_train, dataset == 'APAVA')
    test_refs = references(test, dataset == 'APAVA')
    cache_checks = []
    if dataset == 'APAVA':
        # Cache mismatch is a blocker, not permission to overwrite or ignore it.
        for kind, subjects, refs in [('train', outer_train, outer_refs), ('test', test, test_refs)]:
            key = kind + '_' + '_'.join(map(str, sorted(subjects)))
            short_hash = hashlib.md5(key.encode()).hexdigest()[:8]
            path = root / f'cache/apava_{kind}_{short_hash}.pkl'
            if path.is_file():
                with path.open('rb') as stream:
                    cache = pickle.load(stream)
                if len(cache['X']) != len(refs):
                    raise RuntimeError('APAVA historical cache count mismatch')
                for i, (sid, sample) in enumerate(refs):
                    if int(cache['subject_ids'][i]) != sid or int(cache['y'][i]) != int(arrays[sid][1][sample]):
                        raise RuntimeError('APAVA cache label/subject ordering mismatch')
                    if not np.array_equal(cache['X'][i], arrays[sid][0][sample]):
                        raise RuntimeError('APAVA cache signal ordering mismatch')
                cache_checks.append({'path': str(path.relative_to(root)), 'sha256': digest(path), 'match': True})
            else:
                cache_checks.append({'path': str(path.relative_to(root)), 'status': 'absent; exact raw loader seed42 order used, no cache created'})
    parts = {'train': [r for r in outer_refs if r[0] in train],
             'val': [r for r in outer_refs if r[0] in val], 'test': test_refs}
    if len(parts['train']) != selected['train_samples']:
        raise RuntimeError('Training sample count mismatch')
    import torch

    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, refs):
            self.refs = refs
            self.subject_ids = np.asarray([r[0] for r in refs], dtype=np.int64)

        def __len__(self):
            return len(self.refs)

        def __getitem__(self, index):
            sid, sample = self.refs[index]
            # Same sample-wise float32 conversion as original Dataset.__getitem__.
            x = np.array(arrays[sid][0][sample], dtype=np.float32, copy=True)
            return torch.from_numpy(x), int(arrays[sid][1][sample]), sid, sample

    datasets = {k: IndexedDataset(v) for k, v in parts.items()}
    record = {'dataset': dataset, 'fold_index_zero_based': fold, 'split_seed': 2025,
              'train_subjects': train, 'val_subjects': val, 'test_subjects': sorted(test),
              'sample_counts': {k: len(v) for k, v in parts.items()}, 'assets': assets,
              'cache_checks': cache_checks, 'load_seconds': time.perf_counter() - started,
              'loader_note': 'single-fold references; no all-fold signal duplication; OS page cache not flushed',
              'sample_identity': 'processed subject ID plus within-subject stored index; not raw trial/time metadata',
              'order_sha256': {k: hashlib.sha256(np.asarray(v, dtype='<i8').tobytes()).hexdigest() for k, v in parts.items()}}
    return datasets, record


def verify_model(root, model, mode, torch):
    base = getattr(model, 'model', model)
    if getattr(base.config, 'seq_len', None) != 256 or base.patch_embedding.add_positional_embedding is not False:
        raise RuntimeError('Effective model input config mismatch')
    weights = torch.load(root / 'MOMENT-1-small/pytorch_model.bin', map_location='cpu', weights_only=True)
    if not isinstance(weights, dict) or not all(torch.is_tensor(v) for v in weights.values()):
        raise RuntimeError('Unexpected pretrained checkpoint format')
    state = base.state_dict()
    restored, inactive_buffers = [], []
    for key, value in weights.items():
        if not key.startswith(('encoder.', 'patch_embedding.')):
            continue
        if key == 'patch_embedding.position_embedding.pe' and key not in state:
            if (base.patch_embedding.add_positional_embedding is not False or
                    hasattr(base.patch_embedding, 'position_embedding')):
                raise RuntimeError('Position buffer missing but not demonstrably disabled')
            # PositionalEmbedding registers pe as a deterministic buffer, not
            # a learned parameter. PatchEmbedding creates it only when enabled.
            # Keep the disabled computation unchanged; document this sole
            # intentionally unused checkpoint tensor rather than enabling it.
            inactive_buffers.append({'key': key, 'checkpoint_shape': list(value.shape),
                'reason': 'position embedding explicitly disabled; module absent; deterministic buffer not in active model'})
            continue
        candidate = key
        if mode == 'lora' and key.endswith(('.SelfAttention.q.weight', '.SelfAttention.v.weight')):
            candidate = key[:-7] + '.base.weight'
        if candidate not in state or state[candidate].shape != value.shape or not torch.equal(state[candidate].detach().cpu(), value):
            raise RuntimeError(f'Pretrained backbone restoration mismatch: {key} -> {candidate}')
        restored.append(key)
    if not restored or not any(k.startswith('encoder.') for k in restored) or not any(k.startswith('patch_embedding.') for k in restored):
        raise RuntimeError('No complete encoder/patch restoration check possible')
    params = list(base.named_parameters())
    trainable = [n for n, p in params if p.requires_grad]
    def allowed(name):
        if mode == 'full':
            return True
        if name.startswith('head.'):
            return True
        if mode == 'lora':
            return name.endswith(('.lora_A', '.lora_B'))
        if mode == 'source':
            return '.shared_knowledge.' in name or name.startswith('optimized_shared_factory.')
        return False
    illegal = [n for n in trainable if not allowed(n)]
    if illegal:
        raise RuntimeError(f'Unexpected trainable parameters outside intended groups: {illegal}')
    if not any(n.startswith('head.') for n in trainable):
        raise RuntimeError('No trainable classifier')
    return {'model_class': type(model).__module__ + '.' + type(model).__name__,
            'total_parameters': sum(p.numel() for n, p in params),
            'trainable_parameters': sum(p.numel() for n, p in params if p.requires_grad),
            'trainable_names': trainable, 'restored_backbone_tensors': restored,
            'intentionally_inactive_checkpoint_buffers': inactive_buffers,
            'actual_seq_len': 256, 'add_positional_embedding': False}


def synchronize(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def train_calibration(model, mode, loaders, cfg, settings, output, torch, np,
                      baseline, protocol, source_metrics, smoke=False):
    """Mirror locked source/baseline optimization rules with phase instrumentation.

    Source retains its train-metric pass and un-clipped AdamW. Baselines retain
    clipping and loss collection. Validation BAcc alone selects/early-stops.
    Test labels are never passed into a forward call or any optimizer update.
    """
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(model.parameters() if mode == 'source' else trainable,
                                 lr=settings['learning_rate'] if mode in ('source', 'full') else 1e-4,
                                 weight_decay=settings['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    best, best_epoch, best_state, stale = -1.0, 0, None, 0
    history, gradient_record = [], {}
    base = getattr(model, 'model', model)
    train_sids = sorted(set(loaders['train'].dataset.subject_ids.tolist()))
    val_sids = sorted(set(loaders['val'].dataset.subject_ids.tolist()))
    test_sids = sorted(set(loaders['test'].dataset.subject_ids.tolist()))
    if set(train_sids) & set(val_sids) or set(train_sids) & set(test_sids) or set(val_sids) & set(test_sids):
        raise RuntimeError('Subject overlap')

    def forward(x, sid):
        if mode == 'source':
            out = model.classify(x_enc=x, subject_ids=sid)
            return out.logits, getattr(out, 'aux_loss', 0.0)
        return baseline.get_logits(model, x), 0.0

    def evaluate(part, limit=None):
        model.eval()
        ps, ys, sids, indices = [], [], [], []
        with torch.no_grad():
            for number, (x, y, sid, index) in enumerate(loaders[part]):
                logits, _ = forward(x.to(device), sid.to(device))
                if logits.shape != (len(x), cfg['num_classes']) or not torch.isfinite(logits).all():
                    raise RuntimeError('Invalid evaluation logits')
                ps.append(logits.softmax(dim=1).cpu().numpy())
                # Labels are collected only after predictions, for metrics.
                ys.append(y.numpy())
                sids.append(sid.numpy())
                indices.append(index.numpy())
                if limit is not None and number + 1 >= limit:
                    break
        probs, labels = np.concatenate(ps), np.concatenate(ys)
        pred = probs.argmax(axis=1)
        metrics = (source_metrics(labels, pred, probs[:, 1] if cfg['num_classes'] == 2 else probs, cfg['num_classes'])
                   if mode == 'source' else baseline.compute_metrics(labels, pred, probs, cfg['num_classes']))
        return metrics, {'labels': labels, 'predictions': pred, 'probabilities': probs,
                         'subject_ids': np.concatenate(sids), 'sample_indices': np.concatenate(indices)}

    for epoch in range(1, (1 if smoke else settings['epochs']) + 1):
        synchronize(torch)
        epoch_started = time.perf_counter()
        model.train()
        losses, tr_pred, tr_label, tr_prob = [], [], [], []
        wait_seconds, samples, batches = 0.0, 0, 0
        iterator = iter(loaders['train'])
        while True:
            waited = time.perf_counter()
            try:
                x, y, sid, index = next(iterator)
            except StopIteration:
                wait_seconds += time.perf_counter() - waited
                break
            wait_seconds += time.perf_counter() - waited
            x, y, sid = x.to(device), y.long().to(device), sid.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, aux = forward(x, sid)
            if logits.shape != (len(x), cfg['num_classes']) or not torch.isfinite(logits).all():
                raise RuntimeError('Invalid training logits')
            loss = torch.nn.functional.cross_entropy(logits, y)
            if mode == 'source' and torch.is_tensor(aux) and aux.numel() > 0:
                loss = loss + settings['aux_loss_weight'] * aux
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            if epoch == 1 and batches == 0:
                with_grad = [n for n, p in base.named_parameters() if p.grad is not None]
                without_grad = [n for n, p in base.named_parameters() if p.requires_grad and p.grad is None]
                illegal = [n for n, p in base.named_parameters() if not p.requires_grad and p.grad is not None]
                if illegal or not any(n.startswith('head.') for n in with_grad):
                    raise RuntimeError('Frozen parameter gradient or missing classifier gradient')
                if mode == 'source' and not any('.shared_knowledge.' in n for n in with_grad):
                    raise RuntimeError('No SA-MoE gradients')
                if mode == 'lora' and not any('lora_' in n for n in with_grad):
                    raise RuntimeError('No LoRA gradients')
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError('Non-finite gradients')
                gradient_record = {'first_batch_gradient_names': with_grad,
                                   'trainable_without_first_batch_gradient': without_grad,
                                   'note': 'conditional expert selection can leave a trainable tensor without a batch gradient'}
            if mode != 'source':
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            if mode == 'source':
                for block in base.encoder.block:
                    if hasattr(block, 'clear_aux_losses'):
                        block.clear_aux_losses()
                prob = logits.softmax(dim=1).detach().cpu().numpy()
                tr_pred.extend(prob.argmax(axis=1))
                tr_label.extend(y.detach().cpu().numpy())
                tr_prob.append(prob)
            else:
                losses.append(float(loss.detach().cpu()))
            samples += len(x)
            batches += 1
            if smoke and batches >= 2:
                break
        del iterator
        if not smoke and samples != len(loaders['train'].dataset):
            raise RuntimeError('Incomplete training epoch')
        train_metrics = None
        if mode == 'source':
            probs = np.concatenate(tr_prob)
            train_metrics = source_metrics(np.asarray(tr_label), np.asarray(tr_pred),
                                           probs[:, 1] if cfg['num_classes'] == 2 else probs, cfg['num_classes'])
        synchronize(torch)
        train_seconds = time.perf_counter() - epoch_started
        val_started = time.perf_counter()
        init = None
        if mode == 'source':
            init = protocol.initialize_unseen_subject_embeddings(model, train_sids, val_sids)
        val_metrics, _ = evaluate('val', 1 if smoke else None)
        synchronize(torch)
        val_seconds = time.perf_counter() - val_started
        score = float(val_metrics['balanced_accuracy'])
        if not np.isfinite(score):
            raise RuntimeError('Invalid model selection score')
        scheduler.step(score)
        selected_started = time.perf_counter()
        if score > best + (0 if mode == 'source' else 1e-8):
            best, best_epoch, stale = score, epoch, 0
            # Copy to CPU instead of keeping a second full state on GPU.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        synchronize(torch)
        row = {'epoch': epoch, 'train_seconds': train_seconds, 'validation_seconds': val_seconds,
               'selection_seconds': time.perf_counter() - selected_started,
               'epoch_seconds': time.perf_counter() - epoch_started, 'data_wait_seconds': wait_seconds,
               'train_samples': samples, 'train_batches': batches,
               'mean_loss': float(np.mean(losses)) if losses else None,
               'train_metrics': train_metrics, 'val_metrics': val_metrics,
               'validation_embedding_initialization': init, 'lr_after_scheduler': optimizer.param_groups[0]['lr'],
               'best_epoch': best_epoch, 'no_improvement_epochs': stale}
        history.append(row)
        write_json(output / 'epoch_history.json', history)
        print(f'EPOCH {epoch}/30 train={train_seconds:.1f}s val={val_seconds:.1f}s bacc={score:.6f} best={best_epoch}', flush=True)
        if stale >= settings['early_stop']:
            break
    if best_state is None:
        raise RuntimeError('No selected checkpoint')
    result = {'epochs_completed': len(history), 'best_epoch': best_epoch, 'best_val_bacc': best,
              'early_stopped': not smoke and len(history) < settings['epochs'],
              'history': history, 'gradient_check': gradient_record,
              'smoke': smoke, 'stsa': False, 'precision': 'FP32', 'seed': settings['train_seed']}
    if smoke:
        return result
    saving = time.perf_counter()
    checkpoint = output / 'selected_checkpoint.pt'
    temporary = output / 'selected_checkpoint.pt.tmp'
    with temporary.open('wb') as stream:
        torch.save({'state_dict': best_state, 'best_epoch': best_epoch, 'best_val_bacc': best,
                    'mode': settings.get('artifact_mode', mode), 'split_seed': 2025, 'train_seed': settings['train_seed'],
                    'note': 'calibration checkpoint; optimizer resume state not saved'}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, checkpoint)
    result['checkpoint'] = {'path': checkpoint.name, 'bytes': checkpoint.stat().st_size, 'sha256': digest(checkpoint)}
    result['checkpoint_save_seconds'] = time.perf_counter() - saving
    restore_started = time.perf_counter()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['state_dict'], strict=True)
    for key, tensor in model.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), saved['state_dict'][key]):
            raise RuntimeError(f'Checkpoint round-trip mismatch: {key}')
    synchronize(torch)
    result['checkpoint_restore_verify_seconds'] = time.perf_counter() - restore_started
    del saved, best_state
    test_started = time.perf_counter()
    if mode == 'source':
        result['test_embedding_initialization'] = protocol.initialize_unseen_subject_embeddings(model, train_sids, test_sids)
    test_metrics, records = evaluate('test')
    synchronize(torch)
    if len(records['labels']) != len(loaders['test'].dataset):
        raise RuntimeError('Incomplete test prediction')
    result['test_seconds'] = time.perf_counter() - test_started
    result['test_metrics'] = test_metrics
    record_started = time.perf_counter()
    np.savez_compressed(output / 'test_predictions.npz', **records)
    result['prediction_save_seconds'] = time.perf_counter() - record_started
    return result


def case_run(args):
    root, output = Path(args.project).resolve(), Path(args.case_dir).resolve()
    fold=args.fold
    spec = manifest()
    configure(root)
    started = time.perf_counter()
    report = {'status': 'RUNNING', 'dataset': args.dataset, 'mode': args.mode, 'smoke': args.smoke,
              'fold_index_zero_based': fold, 'errors': []}
    try:
        validate_project(root, spec)
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no CPU timing substituted')
        datasets, data_record = load_one_fold(root, args.dataset, spec, np,args.fold)
        report['data'] = data_record
        write_json(output / 'data_manifest.json', data_record)
        baseline = importlib.import_module('moment_internal_baselines_multidataset')
        protocol = importlib.import_module('experiment_protocol')
        utils = importlib.import_module('utils')
        settings = scalar_settings(root)
        settings["train_seed"]=args.seed
        (utils.set_all_seeds if args.mode == 'source' else baseline.set_all_seeds)(args.seed)
        cfg = baseline.DATASET_CFG[args.dataset]
        loaders = {k: torch.utils.data.DataLoader(v, batch_size=32, shuffle=k == 'train',
                   num_workers=4, pin_memory=True, drop_last=False, multiprocessing_context='fork')
                   for k, v in datasets.items()}
        helper = SimpleNamespace(__name__='calibration_preflight_helper')
        exec(compile(resource_bytes('preflight_helper.py').decode(), 'preflight_helper.py', 'exec'), helper.__dict__)
        building = time.perf_counter()
        if args.mode == 'source':
            model = helper.build_source(root, args.dataset, cfg['num_subjects'], cfg['num_classes'], torch.device('cuda:0'), torch)
        else:
            path = next(p for p in (root / 'MOMENT-1-small-hf', root / 'MOMENT-1-small')
                        if (p / 'config.json').is_file() and (p / 'pytorch_model.bin').is_file())
            model_args = SimpleNamespace(mode=args.mode, model_path=str(path), reduction='concat',
                       lora_targets='q,v', lora_r=8, lora_alpha=16, lora_dropout=0.05)
            model = baseline.build_moment_model(model_args, cfg, torch.device('cuda:0'))
        synchronize(torch)
        report['build_seconds'] = time.perf_counter() - building
        verify_started = time.perf_counter()
        report['model'] = verify_model(root, model, args.mode, torch)
        report['weight_verification_seconds'] = time.perf_counter() - verify_started
        report['cudnn'] = {'deterministic': torch.backends.cudnn.deterministic, 'benchmark': torch.backends.cudnn.benchmark}
        write_json(output / 'model_audit.json', report['model'])
        torch.cuda.reset_peak_memory_stats()
        report['training'] = train_calibration(model, args.mode, loaders, cfg, settings, output,
                            torch, np, baseline, protocol, utils.compute_comprehensive_metrics, args.smoke)
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report['status'] = 'SMOKE_PASS' if args.smoke else 'FULL_SINGLE_FOLD_PASS'
    except BaseException as exc:
        report['status'] = 'FAILED'
        report['errors'].append({'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
        print(traceback.format_exc(), flush=True)
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        write_json(output / 'case_report.json', report)
        print('CASE_STATUS:', report['status'], 'WALL_SECONDS:', round(report['wall_seconds'], 2), flush=True)
    return 0 if report['status'].endswith('PASS') else 2
