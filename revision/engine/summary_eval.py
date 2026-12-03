"""Task-keyed CPU analysis, no source weights or target-driven selection."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, wilcoxon

SEEDS=(2025,2026,2027)
CONTROLS=('linear','lora','full','adapter')
ADAPT=('original','gate','uniform','normalize','detach')
MASKS=tuple(f'mask{i}' for i in range(5))
TIE=1e-12

def require(x,reason):
    if not x:raise ValueError(reason)
def prob(y,p):
    require(p.ndim==2 and len(y)>0 and y.shape==(len(p),) and y.dtype.kind in 'iu' and
            np.all((y>=0)&(y<p.shape[1])) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and
            np.allclose(p.sum(1),1,atol=1e-5), 'invalid labels/probabilities')
def metrics(y,p):
    prob(y,p); yp=p.argmax(1)
    return dict(acc=float(np.mean(y==yp)),ba=float(np.mean([(yp[y==c]==c).mean() for c in np.unique(y)])),
                f1=float(np.mean([2*((yp==c)&(y==c)).sum()/((yp==c).sum()+(y==c).sum()) for c in np.union1d(y,yp)])))
def paired(d,infer=True):
    v=np.asarray(d,dtype=float); require(v.ndim==1 and v.size>0 and np.isfinite(v).all(),'invalid pairs')
    signs=v.copy();signs[np.abs(signs)<=TIE]=0.;nz=signs[signs!=0];w=rankdata(abs(nz))
    rec=dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),rank_biserial=float(np.dot(w,np.sign(nz))/w.sum()) if len(nz) else 0.,
             improved=int((signs>0).sum()),tied=int((signs==0).sum()),degraded=int((signs<0).sum()),differences=v.tolist())
    if infer:
        rng=np.random.default_rng(202512);means=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(1)
        rec.update(ci95_conditional=np.quantile(means,[.025,.975]).tolist(),p=float(wilcoxon(signs).pvalue) if len(nz) else 1.)
    return rec
def holm(items,field):
    # Pre-declared families; no selective removal of ties or non-significant comparisons.
    if not items:return
    adj=0.
    for i,item in enumerate(sorted(items,key=lambda v:v['p'])):
        adj=max(adj,min(1.,(len(items)-i)*item['p']));item[field]=adj
def distance_record(x,s):
    x=np.asarray(x,dtype=np.float64);s=np.asarray(s)
    require(x.ndim==2 and x.shape[1]>0 and len(x)==len(s) and np.isfinite(x).all(),'invalid feature matrix')
    def sums(v):
        n=len(v)
        return (n*float(np.square(v-v.mean(0)).sum()) if n>1 else 0., n*(n-1)//2)
    total,n=sums(x);within=0.;nw=0
    for i in np.unique(s):
        a,b=sums(x[s==i]);within+=a;nw+=b
    return dict(within_msd=within/(nw*x.shape[1]) if nw else None,
                between_msd=max(0.,total-within)/((n-nw)*x.shape[1]) if n>nw else None,
                n_within_pairs=nw,n_between_pairs=n-nw,n_subjects=len(np.unique(s)),n_samples=len(s))
def dist(x,s):
    rec=distance_record(x,s);return [rec['within_msd'],rec['between_msd']]
def style(path):
    with np.load(path,allow_pickle=False) as p:
        s=p['sid'];y=p['y'];out={}
        for key in ('pre','post'):
            x=p[key];out[key]={'all':distance_record(x,s)}
            for cls in np.unique(y):
                mask=y==cls;out[key][str(cls)]=distance_record(x[mask],s[mask])
        af=p['affine'];sid=p['affine_subjects']
        np.testing.assert_array_equal(sid,np.unique(s))
        require(af.shape[:2]==(len(sid),2),'incorrect affine shape')
        out['affine_between_subjects_msd']=[distance_record(af[:,i].reshape(len(af),-1),sid)['between_msd'] for i in (0,1)]
        return out
def mapping(ref,case):
    for part in ('train','test'):
        with np.load(ref/(part+'_features.npz'),allow_pickle=False) as p,np.load(case/(part+'_features.npz'),allow_pickle=False) as q:
            for key in ('sid','ix','y'):np.testing.assert_array_equal(p[key],q[key])
            x=p['route'];z=q['route']
            require(x.shape==z.shape and x.shape==(len(p['sid']),5) and np.isfinite(x).all() and np.isfinite(z).all(),'invalid routing profile')
            if part=='train':perm=linear_sum_assignment(((x[:,:,None]-z[:,None,:])**2).mean(0))[1]
            else:return dict(source_train_permutation=perm.tolist(),target_mean_abs_diff=float(abs(x-z[:,perm]).mean()),dominant_agreement=float(np.mean(x.argmax(1)==z[:,perm].argmax(1))))
def dump(p,v):p.write_text(json.dumps(v,allow_nan=False,ensure_ascii=False),encoding='utf-8')
def analyse(rows,folders,cases,out):
    core={};sub={};diag_subjects={};origin={};sanity={};routes={};styles={};effects={};individuals={};mask_effects={}
    for t,r in sorted(rows.items()):
        ds,m,s,f=t
        # Distinct fold identities may have byte-identical checkpoints but DIFFERENT held-out subjects.
        # Resolve the prediction/report directory by full task (never by checkpoint digest).
        with np.load(folders[t]/'test_predictions.npz',allow_pickle=False) as p:
            y=p['labels'];pr=p['probabilities'];sid=p['subject_ids'];ix=p['sample_indices']
            require(sid.shape==ix.shape==y.shape and sid.dtype.kind in 'iu' and ix.dtype.kind in 'iu','invalid sample ID shape/type')
            ids=np.stack((sid,ix),axis=1)
            require(len(np.unique(ids,axis=0))==len(sid),'duplicate (subject,sample) in a fold')
            sig=hashlib.sha256(np.column_stack((sid,ix,y)).astype('<i8').tobytes()).hexdigest()
            require(sig==sanity.setdefault((ds,f),sig),'test samples differ across methods/seeds')
            v=metrics(y,pr)
            np.testing.assert_allclose([v['ba'],v['f1'],v['acc']],[r['metrics'][k] for k in ('balanced_accuracy','f1_macro','accuracy')],rtol=1e-7,atol=1e-8)
            core[t]=v
            for j in np.unique(sid):
                require(origin.setdefault((ds,int(j)),f)==f,'a held-out subject appears in multiple outer folds')
                k=sid==j;z=metrics(y[k],pr[k]);sub[ds,m,s,int(j)]={'acc':z['acc']} if ds=='APAVA' else z
        if m!='source' or (ds,s,f) not in cases:continue
        case=cases[ds,s,f]
        with np.load(case/'predictions.npz',allow_pickle=False) as p:
            for key,ref in [('labels',y),('subject_ids',sid),('sample_indices',ix)]:np.testing.assert_array_equal(ref,p[key])
            np.testing.assert_allclose(pr,p['source'],rtol=1e-4,atol=1e-5);np.testing.assert_array_equal(pr.argmax(1),p['source'].argmax(1))
            for name in ('source',*MASKS,*ADAPT):
                predicted=p[name];v=metrics(y,predicted);core[ds,'eval_'+name,s,f]=v
                if name in ADAPT:
                    pre=p[name+'_pre'];u=p[name+'_updated'];w=p[name+'_weight'];prob(y,pre)
                    require(u.shape==w.shape==y.shape and u.dtype==np.bool_ and np.all(w>=0) and np.isfinite(w).all(),'invalid update/weight data')
                    pseudo=p[name+'_pseudo'] if name+'_pseudo' in p else pre.argmax(1)  # inherited archives checked for unique maxima
                    require(pseudo.shape==y.shape and pseudo.dtype.kind in 'iu' and np.all((pseudo>=0)&(pseudo<pre.shape[1])), 'invalid pseudo-labels')
                    correct=pseudo==y
                    v.update(update_fraction=float(u.mean()),pseudo_accuracy=float(correct.mean()),updated_pseudo_accuracy=float(correct[u].mean()) if u.any() else None,
                        discrepancy_correct=float(w[correct].mean()) if correct.any() else None,discrepancy_wrong=float(w[~correct].mean()) if (~correct).any() else None)
                sr={}
                for j in np.unique(sid):
                    k=sid==j;sv=metrics(y[k],predicted[k]);sr[str(j)]={'acc':sv['acc']} if ds=='APAVA' else sv
                diag_subjects[f'{ds}/{s}/{f}/{name}']=sr
        styles[f'{ds}/{s}/{f}']={part:style(case/(part+'_features.npz')) for part in ('train','test')}
        if s!=2025 and (ds,2025,f) in cases:routes[f'{ds}/{s}/{f}']=mapping(cases[ds,2025,f],case)
    for ds in sorted({t[0] for t in rows}):
        folds=sorted({t[-1] for t in rows if t[0]==ds});infer=ds!='APAVA'
        complete=all((ds,seed,f) in cases for seed in SEEDS for f in folds)
        control_groups=sorted({t[1] for t in core if t[0]==ds}-{'source','eval_source',*['eval_'+n for n in MASKS]})
        for k in ('ba','f1'):
            def contrast(label,coefficients):
                delta=np.array([[sum(v*core[ds,m,s,f][k] for m,v in coefficients) for f in folds] for s in SEEDS])
                rec=paired(delta.mean(0),infer);rec.update(coefficients=coefficients,seed_mean_differences=delta.mean(1).tolist(),
                    seed_sd=float(delta.mean(1).std(ddof=1)),fold_ids=folds)
                effects[f'{ds}/{label}/{k}']=rec
                return rec
            for m in control_groups:
                if m.startswith('eval_') and not complete:continue
                contrast(m,[('source',1),(m,-1)])
            if infer:
                controls=[effects[f'{ds}/{m}/{k}'] for m in CONTROLS]
                holm(controls[:3],'p_holm_three_legacy_controls')
                holm(controls,'p_holm_four_controls_sensitivity')
            adaptation=[contrast(n+'_minus_original_STSA',[('eval_'+n,1),('eval_original',-1)]) for n in ADAPT[1:]] if complete else []
            if infer:holm(adaptation,'p_holm_four_reliability_contrasts')
            if ds=='SleepEDF':
                group=[effects[f'{ds}/{m}/{k}'] for m in ('no_affine','no_hse','no_affine_hse','dense_no_hse')]
                for left,right in [('no_hse','dense_no_hse'),('no_affine','no_affine_hse'),('no_hse','no_affine_hse')]:
                    group.append(contrast(left+'_minus_'+right,[(left,1),(right,-1)]))
                group.append(contrast('affine_by_hse_interaction',[('source',1),('no_affine',-1),('no_hse',-1),('no_affine_hse',1)]))
                holm(group,'p_holm_eight_component_contrasts')
            # Experts are exchangeable across independently fitted models. Align seeds within
            # each fold via source-training profiles; do not aggregate "expert 0" across folds.
            for f in folds:
                if not all((ds,seed,f) in cases for seed in SEEDS):continue
                raw=[]
                for s in SEEDS:
                    perm=list(range(5)) if s==2025 else routes[f'{ds}/{s}/{f}']['source_train_permutation']
                    raw.append([core[ds,'source',s,f][k]-core[ds,'eval_mask'+str(i),s,f][k] for i in perm])
                mask_effects[f'{ds}/{f}/{k}']=dict(seed_order=SEEDS,masked_effects_in_fold_seed2025_coordinates=raw,
                    mean_per_local_expert=np.mean(raw,axis=0).tolist())
        ids=sorted(j for d,j in origin if d==ds)
        for m in CONTROLS:
            for k in (('acc',) if ds=='APAVA' else ('ba','f1')):
                levels=np.array([[sub[ds,'source',s,j][k] for j in ids] for s in SEEDS]).mean(0)
                comp=np.array([[sub[ds,m,s,j][k] for j in ids] for s in SEEDS]).mean(0)
                individuals[f'{ds}/{m}/{k}']=dict(paired(levels-comp,infer),subject_ids=ids,source_scores=levels.tolist(),comparator_scores=comp.tolist(),
                    joint_best_source_subjects=[j for j,v in zip(ids,levels) if abs(v-levels.max())<=TIE],
                    joint_worst_source_subjects=[j for j,v in zip(ids,levels) if abs(v-levels.min())<=TIE])
        for name in (ADAPT if complete else ()):
            for k in (('acc',) if ds=='APAVA' else ('ba','f1')):
                def sr(which,s,j):return diag_subjects[f'{ds}/{s}/{origin[ds,j]}/{which}'][str(j)][k]
                delta=np.array([[sr(name,s,j)-sr('source',s,j) for j in ids] for s in SEEDS])
                individuals[f'{ds}/STSA_{name}_minus_source/{k}']=dict(paired(delta.mean(0),False),subject_ids=ids,
                    sign='positive = adaptation improved',seed_mean_differences=delta.mean(1).tolist())
    dump(out/'paired.json',effects);dump(out/'subjects.json',individuals);dump(out/'style.json',styles);dump(out/'routing.json',routes)
    dump(out/'expert_local_effects.json',mask_effects);dump(out/'diagnostic_subject_metrics.json',diag_subjects)
    dump(out/'fold_metrics.json',[dict(task=t,metrics=v) for t,v in sorted(core.items())])
    dump(out/'methods.json',dict(scale='0 to 1; multiply scores and differences by 100 for percentage points',
        statistical_unit='Paired seeds averaged within held-out fold first. SleepEDF/REFED folds each hold one subject. APAVA five folds AND participant rows descriptive only.',
        uncertainty='Paired percentile bootstrap over held-out subjects conditional on fitted models (10000 samples, RNG 202512); overlapping LOSO training sets are not independent replications. Wilcoxon signed-rank tests are secondary approximations; report raw p, family adjustment where present, and avoid unconditional significance claims.',
        conventions='Unweighted fold means; BAcc averages recalls for represented true classes; macro-F1 over union of observed and predicted classes (training metric convention). APAVA per-subject score is accuracy only. Differences within 1e-12 treated as ties.',
        grouping='Per dataset and outcome: 3 traditional baselines adjusted jointly; matched adapter reported separately, with frozen 4-control simultaneous Holm sensitivity. SleepEDF component family=8 including interaction; STSA four alternatives vs original. Other comparisons descriptive/exploratory.',
        style='Fixed last-layer summaries; MSD = squared Euclidean distance per coordinate. Null means contrast not estimable, notably between target subjects within single-subject LOSO folds. Class-conditioned distances reported when available. For targets, source-mean initialization does not establish personalization.',
        experts='Permutation determined from source-training routing on matched samples, independently within each fold; evaluated on held-out samples. Raw mask labels do not identify homologous experts across independent folds.'))
