"""SleepEDF seed-2025 M2/M3 source-only variants. Install changes in memory only."""
import ast
import hashlib
import time
import traceback
import types

VARIANT_MODES=('no_affine','no_hse','no_affine_hse','dense_no_hse','source_2ch')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def project_recordings(arrays, np):
    """Fail closed unless stored data reproduce np.repeat(..., 8, axis=0)."""
    projected = {}
    for sid, (x, y) in arrays.items():
        require(x.shape[1:] == (16, 256), 'Expected 16 x 256 SleepEDF data')
        separate = False
        for i in range(0, len(x), 128):
            a = x[i:i + 128]
            require(np.all(a[:, :8] == a[:, 0:1]) and np.all(a[:, 8:] == a[:, 8:9]),
                    'Stored 16 channels do not match the documented consecutive replication')
            separate |= bool(np.any(a[:, 0] != a[:, 8]))
        require(separate, f'Cannot identify two distinct derivations for subject {sid}')
        projected[sid] = (x[:, ::8, :].copy(), y)
    return projected


def read_split(engine, root, spec, np, fold, two):
    if not two:
        return engine.load_one_fold(root, 'SleepEDF', spec, np, fold)
    # Validate the full 16-channel source before reducing. Reuse all original
    # hashes, counts, sample ordering, train/val/test checks and Dataset code.
    src = engine.resource_bytes('source_engine.py').decode()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'load_one_fold')
    body = ast.get_source_segment(src, node)
    marker = '    order = np.asarray(sorted(outer_train), dtype=np.int64)'
    require(body.count(marker) == 1, 'Cannot pin insertion after complete data checks')
    body = body.replace(marker, '    arrays = project_recordings(arrays, np)\n' + marker)
    ns = dict(engine.__dict__, project_recordings=project_recordings)
    exec(compile(body, '<two_channel_loader>', 'exec'), ns)
    datasets, record = ns['load_one_fold'](root, 'SleepEDF', spec, np, fold)
    record['input_projection'] = dict(stored_channels=16, selected_zero_based=[0, 8],
                                      verified_all_replicas_and_subjects=True, shape=[2, 256])
    return datasets, record


def build(engine, root, cfg, torch, two):
    code = engine.resource_bytes('preflight_helper.py').decode()
    if two:
        marker = "'input_channels': 16, 'num_classes': classes"
        require(code.count(marker) == 1, 'Cannot identify unique input-channel configuration')
        code = code.replace(marker, "'input_channels': 2, 'num_classes': classes")
    ns = {'__name__': 'variant_factory'}
    exec(compile(code, 'preflight_helper.py', 'exec'), ns)
    return ns['build_source'](root, 'SleepEDF', cfg['num_subjects'], cfg['num_classes'],
                              torch.device('cuda:0'), torch)


def install(model, mode, torch):
    """Disable only declared output paths. No shared repo source is edited."""
    base = model.model
    blocks = [b.shared_knowledge for b in base.encoder.block]
    c = 2 if mode == 'source_2ch' else 16
    dim = base.config.d_model
    require(len(blocks) == 8 and len({id(m) for m in blocks}) == 8, 'Expected 8 distinct SA-MoE blocks')
    require(base.config.n_channels == c and base.head.linear.in_features == c * dim
            and base.head.linear.out_features == 5, 'Classifier/input geometry mismatch')
    affine_off = mode in ('no_affine', 'no_affine_hse')
    hse_off = mode in ('no_hse', 'no_affine_hse', 'dense_no_hse')
    dense = mode == 'dense_no_hse'
    counters = [dict(identity=0, sparse=0, dense=0) for _ in blocks]

    def bind_affine(m, record):
        original = m._apply_style_alignment
        def identity(this, x, gamma, beta, b, bc, n, d):
            # Use the exact repaired InstanceNorm/reshape path; only its final
            # learned affine is replaced. Style context for HSE is unchanged.
            record['identity'] += 1
            return original(x, torch.ones_like(gamma), torch.zeros_like(beta), b, bc, n, d)
        m._apply_style_alignment = types.MethodType(identity, m)

    def bind_experts(m, record):
        def without_hse(this, x, gates, indices, conditioning):
            if dense:
                record['dense'] += 1
                probs = this._last_router_probs.reshape(-1, this.num_experts)
                require(probs.shape == (x.shape[0], this.num_experts), 'Dense gate shape')
                # Same learned router logits, all five experts active. Retain the
                # same auxiliary loss from the same hypothetical top-2 indices
                # as sparse; these indices do not select the dense output.
                y = torch.zeros_like(x)
                for j in range(this.num_experts):
                    y = y + this.optimized_global_pool.get_expert(j)(x) * probs[:, j:j + 1]
                return y
            record['sparse'] += 1
            y = torch.zeros_like(x)
            for k in range(this.top_k):
                for j in range(this.num_experts):
                    picked = torch.where(indices[:, k] == j)[0]
                    if picked.numel():
                        v = this.optimized_global_pool.get_expert(j)(x[picked])
                        y[picked] += gates[picked, k:k + 1] * v
            return y
        m._calculate_moe_output = types.MethodType(without_hse, m)

    for b, counts in zip(blocks, counters):
        require(b.num_channels == c and b.num_experts == 5 and b.top_k == 2
                and not b.in_tta_mode and not b.in_STSA_tta_mode, 'Unexpected source block configuration')
        require(b.shared_backbone_hypernetwork.style_head[-1].out_features == 2 * c * dim,
                'Style head did not follow input channel count')
        if affine_off:
            b.shared_backbone_hypernetwork.style_head.requires_grad_(False)
            bind_affine(b, counts)
        if hse_off:
            for dead in (b.shared_hyper_expert, b.expert_embeddings, b.shared_backbone_hypernetwork.moe_head):
                dead.requires_grad_(False)
            if affine_off:
                b.subject_embedding.requires_grad_(False)
                b.shared_backbone_hypernetwork.shared_backbone.requires_grad_(False)
            bind_experts(b, counts)
    return dict(mode=mode, channels=c, blocks=len(blocks), affine_enabled=not affine_off, hse_enabled=not hse_off,
                expert_output_gating='learned softmax over all five' if dense else 'original normalized top two',
                aux_rule='unchanged source Switch auxiliary: top-2 indices and full router probabilities',
                counters=counters, stsa=False)


def validate_variant(audit, grad):
    counts = audit['counters']
    seen = grad['first_batch_gradient_names']
    require(any('shared_router.' in n for n in seen), 'Missing learned router gradient')
    for field, fragment in [('affine_enabled', '.style_head.'), ('hse_enabled', '.shared_hyper_expert.')]:
        for i in range(8):
            found = any(f'encoder.block.{i}.shared_knowledge.' in n and fragment in n for n in seen)
            require(found == audit[field], f'Inconsistent gradient in block {i}: {fragment}')
    if not audit['affine_enabled']:
        require(all(b['identity'] > 0 for b in counts), 'Identity affine path not executed in all blocks')
    if not audit['hse_enabled']:
        name = 'dense' if audit['mode'] == 'dense_no_hse' else 'sparse'
        require(all(b[name] > 0 for b in counts), 'Declared expert path not executed in all blocks')


def run(args, root, out):
    import source_engine as e
    start = time.perf_counter()
    report = dict(status='RUNNING', dataset=args.dataset, mode=args.mode, smoke=False, errors=[],
                  fold_index_zero_based=args.fold, split_seed=2025, train_seed=args.seed)
    try:
        require(args.dataset == 'SleepEDF' and args.mode in VARIANT_MODES and args.seed in (2025, 2026, 2027)
                and 0 <= args.fold < 20, 'Variant outside mandatory scope')
        e.configure(root)
        spec = e.manifest()
        e.validate_project(root, spec)
        import numpy as np
        import torch
        import experiment_protocol as protocol
        import moment_internal_baselines_multidataset as baseline
        import utils
        require(torch.cuda.is_available(), 'GPU unavailable')
        # Lock router implementation and derivation mapping (newline normalized).
        for rel, h in {
            'MoE_moment/momentfm/models/layers/SA_MoE_components.py':
                '4234af4a54b2dc10f74aeb673212c4d338cf6d0176076596348aa6615c780a01',
            'preprocessing_sleepedf.py': '9824a4e7408c3794d50008a71d5ed1f304cc3423ff31f1fe96dd1d79d77a85be'
        }.items():
            require(hashlib.sha256((root / rel).read_text(encoding='utf-8-sig').encode()).hexdigest() == h,
                    f'Expected pinned implementation: {rel}')
        two = args.mode == 'source_2ch'
        datasets, data = read_split(e, root, spec, np, args.fold, two)
        report['data'] = data
        e.write_json(out / 'data_manifest.json', data)
        utils.set_all_seeds(args.seed)
        cfg = baseline.DATASET_CFG[args.dataset]
        settings = e.scalar_settings(root)
        settings['train_seed'] = args.seed
        settings['artifact_mode'] = args.mode
        loaders = {k: torch.utils.data.DataLoader(v, batch_size=32, shuffle=k == 'train',
                   num_workers=4, pin_memory=True, drop_last=False, multiprocessing_context='fork')
                   for k, v in datasets.items()}
        model = build(e, root, cfg, torch, two)
        audit = install(model, args.mode, torch)
        report['variant'] = audit
        report['model'] = e.verify_model(root, model, 'source', torch)
        e.write_json(out / 'model_audit.json', dict(report['model'], variant=audit))
        torch.cuda.reset_peak_memory_stats()
        training = e.train_calibration(model, 'source', loaders, cfg, settings, out, torch, np,
                    baseline, protocol, utils.compute_comprehensive_metrics, False)
        report['training'] = training
        validate_variant(audit, training['gradient_check'])
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report['status'] = 'FULL_SINGLE_FOLD_PASS'
    except Exception as ex:
        report['status'] = 'FAILED'
        report['errors'].append(dict(type=type(ex).__name__, message=str(ex), traceback=traceback.format_exc()))
        print(traceback.format_exc(), flush=True)
    finally:
        report['wall_seconds'] = time.perf_counter() - start
        e.write_json(out / 'case_report.json', report)
        print('CASE_STATUS:', report['status'], 'WALL_SECONDS:', round(report['wall_seconds'], 2), flush=True)
    return 0 if report['status'] == 'FULL_SINGLE_FOLD_PASS' else 2
