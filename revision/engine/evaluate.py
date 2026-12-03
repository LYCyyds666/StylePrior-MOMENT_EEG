"""Fold-local evaluation. No source optimizer, no checkpoint writes."""
import ast, contextlib, hashlib, json, statistics, time, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import source_engine as e

def js(p):return json.loads(p.read_bytes())
def save(p,x):p.write_text(json.dumps(x,allow_nan=False),encoding='utf-8')
def batches(data,ids,n):
    for i in range(0,len(ids),n):
        samples=[data[j] for j in ids[i:i+n]]
        yield (torch.stack([r[0] for r in samples]).cuda(),torch.tensor([r[2] for r in samples],device='cuda'),
               np.array([r[1] for r in samples]),np.array([r[3] for r in samples]))
def subject_panel(data,n):
    """Lowest eligible held-out ID, then original within-subject stream order; no labels/scores."""
    for sid in np.unique(data.subject_ids):
        indices=np.flatnonzero(data.subject_ids==sid)
        if len(indices)>=n:return int(sid),indices[:n]
    raise ValueError(f'No held-out subject has the {n} required observations')
def fold_parts(root,ds,f):
    e.configure(root)
    return e.load_one_fold(root,ds,e.manifest(),np,f)
def owned_model(root,r,folder):
    import moment_internal_baselines_multidataset as baseline, utils,preflight_helper
    ds,m,s,f=r['task'];cfg=baseline.DATASET_CFG[ds]
    (utils.set_all_seeds if m in ('source','adapter') else baseline.set_all_seeds)(s)
    path=folder/r['checkpoint_record']['path']
    assert not path.is_symlink() and e.digest(path)==r['checkpoint_record']['sha256']
    saved=torch.load(path,weights_only=True,map_location='cpu');state=saved['state_dict']
    if m in ('source','adapter'):
        model=preflight_helper.build_source(root,ds,cfg['num_subjects'],cfg['num_classes'],torch.device('cuda:0'),torch)
        if m=='adapter':
            import adapter_engine
            width=js(folder/'adapter_audit.json')['width']
            adapter_engine.install(model.model,model.model.config.d_model,width,torch)
        fn=lambda x,sid:model.classify(x_enc=x,subject_ids=sid if m=='source' else None).logits
    else:
        ck=next(p for p in (root/'MOMENT-1-small-hf',root/'MOMENT-1-small') if (p/'pytorch_model.bin').is_file() and (p/'config.json').is_file())
        args=types.SimpleNamespace(mode=m,model_path=str(ck),reduction='concat',lora_targets='q,v',lora_r=8,lora_alpha=16,lora_dropout=.05)
        model=baseline.build_moment_model(args,cfg,torch.device('cuda:0'))
        fn=lambda x,sid:baseline.get_logits(model,x)
    model.load_state_dict(state,strict=True);model.eval()
    for param in model.parameters():param.requires_grad_(False)
    return model,fn
def init(model,dm,part):
    import experiment_protocol as proto
    proto.initialize_unseen_subject_embeddings(model,dm['train_subjects'],dm[part+'_subjects'])
class ReplayDifference(Exception):pass

def replay(fn,data,path):
    probs=[];ys=[]
    with torch.no_grad():
        for x,s,y,_ in batches(data,list(range(len(data))),32):
            probs.append(fn(x,s).softmax(1).cpu().numpy());ys.append(y)
    prob=np.concatenate(probs)
    with np.load(path/'test_predictions.npz',allow_pickle=False) as p:
        assert list(zip(p['subject_ids'],p['sample_indices']))==data.refs
        np.testing.assert_array_equal(np.concatenate(ys),p['labels'],err_msg='data/archive label mismatch')
        ref=p['probabilities']
        info={'case':str(path), 'shape':list(prob.shape), 'archive_shape':list(ref.shape)}
        if prob.shape==ref.shape:
            finite=bool(np.isfinite(prob).all() and np.isfinite(ref).all())
            info.update(finite=finite, outside=int((~np.isclose(prob,ref,rtol=1e-4,atol=1e-5).all(axis=1)).sum()),
                        class_changes=int((prob.argmax(1)!=p['predictions']).sum()),max_abs_error=float(np.max(np.abs(prob-ref))) if finite else None)
        print('STRICT_REPLAY:', json.dumps(info,allow_nan=False),flush=True)
        if not info.get('finite'):raise ValueError('invalid replay shape/nonfinite archive or output')
        if info.get('finite') and info['shape']==info['archive_shape'] and (info['outside'] or info['class_changes']):
            info.update(kind='CLASS_CHANGED' if info['class_changes'] else 'PROBABILITY_ONLY',rtol=1e-4,atol=1e-5)
            raise ReplayDifference(info)
        assert prob.shape==p['probabilities'].shape and np.allclose(prob,p['probabilities'],rtol=1e-4,atol=1e-5) and np.array_equal(prob.argmax(1),p['predictions']), 'checkpoint replay mismatch'
    return prob
def discrepancy_fn(root):
    # Lift the *original* temporal/spatial discrepancy calculation unchanged from pinned code.
    tree=ast.parse((root/'two_stage_training_multidataset.py').read_text(encoding='utf-8-sig'))
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='STSA')
    parent=next(n for n in ast.walk(fn) if isinstance(n,ast.With) and any(isinstance(k,ast.Assign) and ast.unparse(k.targets[0])=='discrepancy_weights' for k in n.body))
    i=next(i for i,k in enumerate(parent.body) if isinstance(k,ast.Assign) and ast.unparse(k.targets[0])=='discrepancy_weights')
    assert isinstance(parent.body[i+1],ast.For) and isinstance(parent.body[i+2],ast.If)
    d=ast.parse('def weights(model,inputs,device): pass');d.body[0].body=parent.body[i:i+3]+[ast.Return(value=ast.Name(id='final_discrepancy',ctx=ast.Load()))]
    ns={'torch':torch};exec(compile(ast.fix_missing_locations(d),'pinned_discrepancy','exec'),ns);return ns['weights']
def blocks(model):return [b.shared_knowledge for b in model.model.encoder.block]
@contextlib.contextmanager
def reset_stream(model):
    from MoE_moment.momentfm.models.layers.SA_MoE import StyleAdaptor
    bs=blocks(model)
    ada=StyleAdaptor(num_channels=16,feature_dim=model.model.config.d_model).cuda()
    assert sum(p.numel() for p in ada.parameters())==16384
    for b in bs:b.switch_to_STSA(ada)
    try:yield torch.optim.Adam(ada.parameters(),lr=.0005)
    finally:
        for b in bs:b.switch_to_pretrain_mode()
def step(model,fn,opt,dis,x,s,rule,threshold):
    opt.zero_grad(set_to_none=True);logits=fn(x,s);before=logits.detach().softmax(1)
    pseudo=logits.detach().argmax(1)
    w=dis(model,x,x.device);assert w.shape==(len(x),) and torch.isfinite(w).all()
    mask=before.amax(1)>=threshold if rule=='gate' else torch.ones(len(x),dtype=torch.bool,device=x.device)
    if mask.any():
        ce=F.cross_entropy(logits,pseudo,reduction='none')
        weights={'uniform':lambda:torch.ones_like(w),'normalize':lambda:w/w.mean().clamp_min(1e-8),'detach':lambda:w.detach()}.get(rule,lambda:w)()
        loss=(weights[mask]*ce[mask]).mean();assert torch.isfinite(loss);loss.backward();opt.step()
    with torch.no_grad():after=fn(x,s).softmax(1)
    assert torch.isfinite(after).all()
    return before,after,w.detach(),mask,pseudo
def subset(data,n):
    ids=data.subject_ids
    return sorted(j for sid in np.unique(ids) for j in np.flatnonzero(ids==sid)[np.linspace(0,sum(ids==sid)-1,min(n,sum(ids==sid)),dtype=int)].tolist())
def calibration(model,fn,ds,dm):
    # Fixed source-validation confidence quantile; target labels never select a cutoff.
    init(model,dm,'val');confidence=[];ids=subset(ds['val'],64)
    with reset_stream(model),torch.no_grad():
        for x,s,_,_ in batches(ds['val'],ids,64):confidence.extend(fn(x,s).softmax(1).amax(1).cpu().tolist())
    init(model,dm,'test')
    return float(np.quantile(confidence,.75))
def mask_main(model,idx):
    b=blocks(model)[-1];original=b._calculate_moe_output;hits=[0]
    @contextlib.contextmanager
    def apply():
        def calc(*args,**kwargs):
            expert=b.optimized_global_pool.get_expert(idx)
            def zero(mod,inputs,out):
                hits[0]+=len(out);return torch.zeros_like(out)
            h=expert.register_forward_hook(zero)
            try:return original(*args,**kwargs)
            finally:h.remove()
        b._calculate_moe_output=calc
        try:yield hits
        finally:del b._calculate_moe_output
    return apply()
def probe(model,fn,data,out,part):
    # For each participant, equally spaced stored positions; same sample IDs across seeds.
    b=blocks(model)[-1];orig=b._apply_style_alignment;buf={};rows={}
    def wrap(h,g,bt,B,BC,S,D):
        z=orig(h,g,bt,B,BC,S,D)
        for name,t in [('pre',h),('post',z)]:
            t=t.reshape(B,-1,D);buf[name]=torch.cat((t.mean(1),t.std(1,unbiased=False)),1)
        # Keep the full per-channel affine per subject separately; it is constant within source-only subject.
        buf['gamma']=g;buf['beta']=bt
        return z
    b._apply_style_alignment=wrap;aff={}
    try:
        with torch.no_grad():
            for x,s,y,ix in batches(data,subset(data,24),32):
                fn(x,s);ids=s.cpu().numpy();route=b._last_router_probs.reshape(len(x),-1,5).mean(1)
                for k,v in dict(sid=ids,ix=ix,y=y,pre=buf['pre'].cpu().numpy(),post=buf['post'].cpu().numpy(),route=route.cpu().numpy()).items():rows.setdefault(k,[]).append(v)
                for j,key in enumerate(ids):
                    if int(key) not in aff:aff[int(key)]=np.stack([buf[n][j].cpu().numpy() for n in ('gamma','beta')])
    finally:del b._apply_style_alignment
    np.savez_compressed(out/(part+'_features.npz'),**{k:np.concatenate(v) for k,v in rows.items()},affine_subjects=sorted(aff),affine=np.stack([aff[s] for s in sorted(aff)]))
def check_reference(original,pp,labels,folder,nc):
    np.testing.assert_array_equal(original['labels'],labels,err_msg='STSA reference sample labels differ')
    ref=np.asarray(original['probabilities']);actual=pp[:,1] if nc==2 else pp
    if ref.shape!=actual.shape or not np.isfinite(ref).all() or not np.isfinite(actual).all():raise ValueError('invalid STSA reference probabilities')
    predicted=np.asarray(original['predictions'])
    if predicted.shape!=(len(pp),):raise ValueError('invalid STSA reference classes')
    # Preserve v5 np.testing.assert_allclose(actual=original, desired=our output).
    bad=~np.isclose(ref,actual,rtol=1e-4,atol=1e-5)
    outside=int(bad.reshape(len(pp),-1).any(1).sum())
    changes=int((predicted!=pp.argmax(1)).sum())
    if outside or changes:
        raise ReplayDifference(dict(case=str(folder),stage='STSA_REFERENCE',kind='CLASS_CHANGED' if changes else 'PROBABILITY_ONLY',
            outside=outside,class_changes=changes,shape=list(ref.shape),max_abs_error=float(abs(ref-actual).max()),finite=True,rtol=1e-4,atol=1e-5))

def study(root,record,folder,out):
    dsname,_,seed,fold=record['task'];ds,dm=fold_parts(root,dsname,fold);model,fn=owned_model(root,record,folder)
    init(model,dm,'test');base=replay(fn,ds['test'],folder);th=calibration(model,fn,ds,dm)
    dis=discrepancy_fn(root);data=ds['test']
    probe(model,fn,ds['train'],out,'train');probe(model,fn,data,out,'test')
    preds={'source':base};hits=[]
    for expert in range(5):
        with mask_main(model,expert) as seen,torch.no_grad():
            preds['mask'+str(expert)]=np.concatenate([fn(x,s).softmax(1).cpu().numpy() for x,s,_,_ in batches(data,list(range(len(data))),32)])
            hits.append(seen[0])
    for rule in ('original','gate','uniform','normalize','detach'):
        print('STSA',rule,flush=True)
        pre=np.empty_like(base);post=np.empty_like(base);weight=np.empty(len(base),np.float32);update=np.empty(len(base),bool);pseudo=np.empty(len(base),np.int64)
        for sid in np.unique(data.subject_ids):
            ids=np.flatnonzero(data.subject_ids==sid)
            with reset_stream(model) as opt:
                pos=0
                for x,s,_,_ in batches(data,ids,64):
                    a,b,w,u,pl=step(model,fn,opt,dis,x,s,rule,th)
                    ii=ids[pos:pos+len(x)];pos+=len(x)
                    pre[ii],post[ii],weight[ii],update[ii],pseudo[ii]=[v.cpu().numpy() for v in (a,b,w,u,pl)]
                assert pos==len(ids)
        preds.update({rule:post,rule+'_pre':pre,rule+'_weight':weight,rule+'_updated':update,rule+'_pseudo':pseudo})
    with np.load(folder/'test_predictions.npz',allow_pickle=False) as p:
        preds.update({k:p[k] for k in ('labels','subject_ids','sample_indices')})
    reference_info=None
    if seed==2025 and (fold==0 or __import__('os').environ.get('STYLEPRIOR_REFERENCE')=='1'):
        # Compare two consecutive batches against the pinned original function, not just a formula.
        from MoE_moment.momentfm.models.layers.SA_MoE import StyleAdaptor
        reference_sid,reference_ids=subject_panel(data,128)
        class Triple(torch.utils.data.Dataset):
            ids=reference_ids
            def __len__(self):return len(self.ids)
            def __getitem__(self,i):return data[self.ids[i]][:3]
        nc=base.shape[1]
        lift=e.lift(root/'two_stage_training_multidataset.py','STSA',dict(torch=torch,np=np,F=F,optim=torch.optim,DataLoader=torch.utils.data.DataLoader,StyleAdaptor=StyleAdaptor,input_channels=16,num_classes=nc,device=torch.device('cuda'),compute_comprehensive_metrics=lambda *a:{}))
        original=lift(model,torch.utils.data.DataLoader(Triple(),batch_size=64),tta_lr=.0005,tta_steps_per_batch=1,tta_batch_size=64)
        pp=preds['original'][Triple.ids]
        check_reference(original,pp,preds['labels'][Triple.ids],folder,nc)
        reference_info=dict(subject=reference_sid,samples=128,consecutive_batches=2,first_within_subject_index=int(data.refs[reference_ids[0]][1]))
    for k,v in preds.items():assert np.isfinite(v).all()
    np.savez_compressed(out/'predictions.npz',**preds)
    save(out/'details.json',dict(gate_threshold=th,expert_token_hits=hits,layer_zero_based=7,checkpoint=record['checkpoint_record']['sha256'],test_samples=len(base),original_reference=reference_info))
def timed_forward(model,fn,opt,dis,x,s):
    # No data-dependent bool(Tensor) / .cpu() / explicit synchronization in the timed region.
    # Keep the original update, followed by a second forward returning post-update probabilities.
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        logits=fn(x,s);w=dis(model,x,x.device)
        labels=logits.detach().argmax(1)
        loss=(w*F.cross_entropy(logits,labels,reduction='none')).mean()
        loss.backward();opt.step()
    with torch.no_grad():return fn(x,s).softmax(1)
def profile(root,dsname,rows,folders,out,only_mode):
    ds,dm=fold_parts(root,dsname,0);subject,ids=subject_panel(ds['test'],5*32)
    # Every method uses exactly the same device-resident input panel. Loading and host transfer
    # are outside timing. Each round has a fresh stream; never adapt to a batch already seen.
    results={}
    defaults=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    for mode in (only_mode,):
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=defaults
        task=dsname,mode,2025,0;r=rows[task];path=folders[task]
        model,fn=owned_model(root,r,path)
        if mode=='source':init(model,dm,'test')
        replay(fn,ds['test'],path)
        panel=[(x,s) for x,s,_,_ in batches(ds['test'],ids,32)]
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        source_parameters=sum(v.numel() for v in model.parameters())
        for name in ([mode,'STSA'] if mode=='source' else [mode]):
            times=[];resident=[];peaks=[]
            dis=discrepancy_fn(root) if name=='STSA' else None
            for round_idx in range(6): # kernel warm-up round excluded, then 5 x 4 timed batches
                with (reset_stream(model) if name=='STSA' else contextlib.nullcontext()) as opt:
                    for i,(x,s) in enumerate(panel):
                        # Adam's first-step state allocation excluded by the first (untimed) batch.
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        mem=torch.cuda.memory_allocated();t=time.perf_counter()
                        prob=timed_forward(model,fn,opt,dis,x,s)
                        torch.cuda.synchronize();elapsed=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated()
                        assert torch.isfinite(prob).all() and torch.allclose(prob.sum(1),torch.ones_like(prob[:,0]),atol=1e-5)
                        del prob
                        if round_idx and i:times.append(elapsed);resident.append(mem);peaks.append(peak)
                del opt
            assert len(times)==20
            results[name]=dict(batch=32,fp32=True,tf32=False,wall_seconds=times,median_ms=1000*statistics.median(times),samples_per_s=32/statistics.mean(times),peak_allocated_bytes=max(peaks),peak_increment_over_warm_bytes=max(p-m for p,m in zip(peaks,resident)),warm_allocated_bytes=resident,checkpoint_bytes=r['checkpoint_record']['bytes'],parameters=source_parameters,online_trainable_parameters=16384 if name=='STSA' else 0)
        del fn,model
        import gc
        gc.collect();torch.cuda.empty_cache()
    save(out/('efficiency_'+only_mode+'.json'),dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,measurements=results,subject=subject,within_subject_indices=[int(ds['test'].refs[i][1]) for i in ids],protocol='device-resident FP32/TF32-off panel; original STSA post-update probabilities vs inference probabilities; 1 warm round and 5 independent rounds of 1 warm + 4 timed batches. GPU model execution only; raw latency includes CPU launch and final synchronization, not data transfer, initialization or logging.'))
