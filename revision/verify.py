"""Check the published revisions using aggregate records only (stdlib; no subjects)."""
import csv, hashlib, json, math, statistics
from pathlib import Path

root=Path(__file__).resolve().parent
def table(p):
    with (root/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def require(ok,why):
    if not ok:raise ValueError(why)

def close(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12), label)

def verify_aggregates(ds, core, extra):
    adapt = ['original', 'gate', 'uniform', 'normalize', 'detach']
    seeds = (2025, 2026, 2027)
    private_free = json.loads((root/'aggregate_checksums.json').read_text())
    files = {p.relative_to(root).as_posix() for p in (root/'tables').glob('*.tsv')}
    require(set(private_free) == files | {'experiments.tsv', 'replay_summary.json',
            'analysis/efficiency.json', 'analysis/private_inputs.json'}, 'checksum coverage')
    for filename, expected in private_free.items():
        raw = (root/filename).read_bytes().replace(b'\r\n', b'\n')
        require(hashlib.sha256(raw).hexdigest() == expected, 'aggregate checksum mismatch: ' + filename)

    capacity = table('tables/adapter_capacity.tsv')
    require(len(capacity)==len(ds) and {r['dataset'] for r in capacity}==set(ds), 'capacity coverage')
    for r in capacity:
        target, actual, delta = (int(r[k]) for k in ('sa_moe_trainable','adapter_trainable','adapter_minus_sa_moe'))
        width, blocks, head = (int(r[k]) for k in ('adapter_hidden_width','verified_blocks','classifier_head_trainable'))
        # Eight independent pre-LN / down / up blocks. Include both biases and LN scale + bias.
        dim = 512
        require(int(r['n_audited_fits'])==ds[r['dataset']]*len(seeds) and blocks==8, 'capacity fit/block counts')
        require(actual==head+blocks*((2*dim+1)*width+3*dim), 'adapter parameter formula')
        require(actual-target==delta and abs(delta/target)<=0.01, 'capacity matching tolerance')
        close(delta/target, r['relative_difference'], 'capacity signed relative difference')

    seed_rows = table('tables/seed_means.tsv')
    values = {(r['dataset'], r['method'], int(r['seed'])): r for r in seed_rows}
    grid = {(d,m,s) for d in ds for m in core+adapt+(extra if d=='SleepEDF' else []) for s in seeds}
    require(len(seed_rows) == len(values) and set(values) == grid, 'seed score coverage')
    groups = {
        'T1_same_backbone': {(d,m) for d in ds for m in core},
        'T2_sleep_ablation_inputs': {('SleepEDF',m) for m in extra+['source']},
        'T3_STSA': {(d,m) for d in ds for m in adapt+['source']},
    }
    for name, expected in groups.items():
        rows = table('tables/' + name + '.tsv')
        require(len(rows)==len(expected) and {(r['dataset'],r['method']) for r in rows}==expected, name+' coverage')
        for row in rows:
            for metric in ('ba','f1','acc'):
                data = [float(values[row['dataset'],row['method'],s][metric]) for s in seeds]
                close(statistics.mean(data), row[metric+'_mean'], name+' mean')
                close(statistics.stdev(data), row[metric+'_std'], name+' seed SD')

    # Contrast means and seed SDs are recoverable without subject-level pairs.
    # Rank effects, Wilcoxon tests and bootstrap CIs themselves are not.
    for row in table('tables/T4_paired_contrasts.tsv'):
        d, metric = row['dataset'],row['metric']
        terms = [t.split('*') for t in row['formula'].split()]
        data = [sum(int(w)*float(values[d,m,s][metric]) for w,m in terms) for s in seeds]
        close(statistics.mean(data), row['mean'], 'T4 mean: '+row['contrast'])
        close(statistics.stdev(data), row['seed_sd'], 'T4 seed SD: '+row['contrast'])
    for name in ('T4_paired_contrasts','T5_subject_changes'):
        for row in table('tables/'+name+'.tsv'):
            n = ds[row['dataset']]
            if name == 'T5_subject_changes' and row['dataset'] == 'APAVA':
                n = 23  # five test folds contain 23 subjects, not five subjects
            require(int(row['n']) == n == sum(int(row[k]) for k in ('improved','tied','degraded')), name+' pairing counts')

    routes = table('tables/routing_by_seed.tsv')
    pairs = {(r['dataset'], int(r['comparison_seed'])) for r in routes}
    require(len(routes)==6 and pairs=={(d,s) for d in ds for s in (2026,2027)}, 'routing seed coverage')
    summary = table('tables/T10_routing.tsv')
    require(len(summary)==len(ds) and {x['dataset'] for x in summary}==set(ds), 'T10 coverage')
    for row in summary:
        d = row['dataset']
        rr = [v for v in routes if v['dataset']==d]
        require(all(int(r['reference_seed'])==2025 and int(r['n_folds'])==ds[d] for r in rr),'T10 pair counts: '+d)
        n = sum(int(r['n_folds']) for r in rr)
        require(n==int(row['n_available']), 'T10 published count: '+d)
        for field in ('dominant_agreement','routing_MAE'):
            close(sum(float(r[field])*int(r['n_folds']) for r in rr)/n, row[field], 'T10 '+field+': '+d)

    replay = json.loads((root/'replay_summary.json').read_text())
    outside = {'APAVA':1, 'SleepEDF':3, 'REFED':3}
    require(len(replay)==len(ds) and {r['dataset'] for r in replay}==set(ds), 'replay coverage')
    for r in replay:
        require((r['seed'], r['fold'], r['rows_outside'], r['class_changes'],
                 r['historical_probability_gate'], r['current_device_max_abs_error']) ==
                (2025, 0, outside[r['dataset']], 0, 'HELD', 0), 'historical replay disclosure')

def main():
    mf=json.loads((root/'engine/manifest.json').read_text())
    for name,h in mf['code_hashes'].items():
        b=(root.parent/name).read_bytes().replace(b'\r\n',b'\n')
        require(hashlib.sha256(b).hexdigest()==h,'code mismatch: '+name)
    ds={'APAVA':5,'SleepEDF':20,'REFED':32}
    core=['source','adapter','linear','lora','full']
    extra=['no_affine','no_hse','no_affine_hse','dense_no_hse','source_2ch']
    planned={(d,m,s,f) for d,n in ds.items() for m in core+(extra if d=='SleepEDF' else []) for s in (2025,2026,2027) for f in range(n)}
    ledger=table('experiments.tsv')
    keys={(r['dataset'],r['method'],int(r['seed']),int(r['fold'])) for r in ledger}
    require(len(ledger)==1155 and keys==planned,'missing or duplicate tasks')
    verify_aggregates(ds, core, extra)
    print(f'PASS: {len(mf["code_hashes"])} core fingerprints, 1155 distinct fits, aggregate file checksums, '
          'matched-adapter parameter formula and 171-fit coverage; '
          'T1-T3, T4 contrast means/seed SDs and T10 recomputed from public seed aggregates '
          '(114 routing pairs). Seven historical probability exceptions retained; no trial replay or training.')
if __name__=='__main__':main()
