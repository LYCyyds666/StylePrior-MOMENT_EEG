"""Verify the public ledger and recompute the revision's principal table (stdlib only)."""
import csv, hashlib, json, math, statistics
from pathlib import Path

root=Path(__file__).resolve().parent
def table(p):
    with (root/p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def require(ok,why):
    if not ok:raise ValueError(why)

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
    seeds=table('tables/seed_means.tsv')
    main=table('tables/T1_same_backbone.tsv')
    require(len(main)==15 and {(r['dataset'],r['method']) for r in main}=={(d,m) for d in ds for m in core},'T1 coverage')
    for row in main:
        rr=[r for r in seeds if (r['dataset'],r['method'])==(row['dataset'],row['method'])]
        require(sorted(int(r['seed']) for r in rr)==[2025,2026,2027],'missing or duplicate seeds')
        for k in ('ba','f1','acc'):
            v=[float(r[k]) for r in rr]
            for tag,fn in [('mean',statistics.mean),('std',statistics.stdev)]:
                require(math.isclose(fn(v),float(row[k+'_'+tag]),abs_tol=1e-12),'T1 numerical mismatch')
    require({r['dataset']:int(r['n_available']) for r in table('tables/T10_routing.tsv')}=={d:2*n for d,n in ds.items()},'routing coverage')
    print('PASS: 13 code fingerprints, 1155 distinct fits, 15 main table rows, 114 routing pairs; no training.')
if __name__=='__main__':main()
