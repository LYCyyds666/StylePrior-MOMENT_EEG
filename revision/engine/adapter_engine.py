import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback
import zipfile
import time
import kernel as k

def install(base,dim,width,torch):
    nn=torch.nn
    blocks=base.encoder.block
    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm=nn.LayerNorm(dim)
            self.down=nn.Linear(dim,width)
            self.up=nn.Linear(width,dim)
        def forward(self,x,subject_ids=None):
            assert subject_ids is None
            return x+self.up(torch.nn.functional.gelu(self.down(self.norm(x))))
        def get_aux_loss(self):
            return self.up.weight.new_zeros(())
        def clear_aux_losses(self):
            pass
    # Keep original attention, FFN wrapper and head; replace only the branch
    # whose output the source-stage block actually returns.
    del base.optimized_shared_factory
    for block in blocks:
        block.shared_knowledge=None
        block.adaptive_knowledge=None
    base.requires_grad_(False)
    for block in blocks:
        block.shared_knowledge=Adapter().to(next(base.parameters()).device)
    base.head.requires_grad_(True)

def run(root, out, fold, seed, dataset):
    k.configure(root)
    spec=k.manifest()
    hashes=k.validate_project(root,spec)
    import torch
    import numpy as np
    from torch import nn
    from sklearn.metrics import balanced_accuracy_score, f1_score
    import moment_internal_baselines_multidataset as baseline
    import utils
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU")
    assert dataset in ('SleepEDF','REFED','APAVA')
    start=time.monotonic()
    ds,data=k.load_one_fold(root,dataset,spec,np,fold)
    k.write_json(out/'data_manifest.json',data)
    cfg=baseline.DATASET_CFG[dataset]
    helper=SimpleNamespace(__name__='pilot_helper')
    exec(compile(k.resource_bytes('preflight_helper.py'),'preflight_helper.py','exec'),helper.__dict__)
    utils.set_all_seeds(seed)
    model=helper.build_source(root,dataset,cfg['num_subjects'],cfg['num_classes'],torch.device('cuda:0'),torch)
    ref=k.verify_model(root,model,'source',torch)
    base=model.model
    blocks=base.encoder.block
    assert len(blocks)==8 and model.reduction=='concat'
    head_count=sum(p.numel() for p in base.head.parameters())
    target=ref['trainable_parameters']
    dim=base.config.d_model
    assert dim==512
    # Per block: two dense projections with biases and a pre-LayerNorm.
    width=round(((target-head_count)/len(blocks)-3*dim)/(2*dim+1))
    install(base,dim,width,torch)
    audit=k.verify_model(root,model,'source',torch)
    actual=audit['trainable_parameters']
    if abs(actual/target-1)>0.01 or any(not (n.startswith('head.') or '.shared_knowledge.' in n) for n in audit['trainable_names']):
        raise RuntimeError('Capacity or trainable parameter scope mismatch')
    # Verify the real block forwards post-attention activations to the adapter
    # and returns exactly its output, including the residual already inside it.
    seen={}
    handles=[]
    for i,block in enumerate(blocks):
        def att(m,args,result,i=i):
            seen[i]=[result[0]]
        def adapter(m,args,result,i=i):
            assert args[0] is seen[i][0]
            seen[i].append(result)
        def end(m,args,result,i=i):
            assert result[0] is seen[i][1]
            seen[i]=True
        handles.extend([block.layer[0].register_forward_hook(att),
                        block.shared_knowledge.register_forward_hook(adapter),
                        block.register_forward_hook(end)])
    model.eval()
    with torch.no_grad():
        x=ds['train'][0][0].unsqueeze(0).cuda()
        logits=model.classify(x_enc=x,subject_ids=None).logits
        assert torch.isfinite(logits).all() and all(seen.get(i) is True for i in range(8))
    for handle in handles:
        handle.remove()
    k.write_json(out/'adapter_audit.json',dict(target=target,actual=actual,relative_error=actual/target-1,
        width=width,head=head_count,path_verified_blocks=8,architecture='8 independent dense residual pre-LN MLPs; GELU; hidden width chosen by nearest trainable count; no subject IDs, router, HSE or STSA',
        reference=ref,adapter=audit,project_hashes=hashes,device=torch.cuda.get_device_name(0)))
    print('CAPACITY_AND_PATH_PASS',target,actual,'width',width,flush=True)
    utils.set_all_seeds(seed)
    loaders={key:torch.utils.data.DataLoader(v,batch_size=32,shuffle=key=='train',num_workers=4,
        pin_memory=True,multiprocessing_context='fork') for key,v in ds.items()}
    settings=k.scalar_settings(root)
    settings["train_seed"]=seed
    result=k.train_calibration(model,'adapter',loaders,cfg,settings,out,torch,np,baseline,None,utils.compute_comprehensive_metrics)
    with np.load(out/'test_predictions.npz',allow_pickle=False) as p:
        y,yp=p['labels'],p['predictions']
        assert np.array_equal(yp,p['probabilities'].argmax(axis=1))
        assert list(zip(p['subject_ids'],p['sample_indices']))==ds['test'].refs
        metrics=result['test_metrics']
        assert np.isclose(metrics['balanced_accuracy'],balanced_accuracy_score(y,yp))
        assert np.isclose(metrics['f1_macro'],f1_score(y,yp,average='macro'))
    return dict(status='MATCHED_ADAPTER_PASS',dataset=dataset,fold=fold,split_seed=2025,train_seed=seed,
                wall_seconds=time.monotonic()-start,settings=settings,training=result)
