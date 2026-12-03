"""Run one explicitly selected fold from the repository root (Linux/CUDA)."""
import argparse
import json
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['APAVA','SleepEDF','REFED'], required=True)
    parser.add_argument('--mode', choices=['source','adapter','linear','lora','full','no_affine','no_hse','no_affine_hse','dense_no_hse','source_2ch'], required=True)
    parser.add_argument('--seed', type=int, choices=[2025,2026,2027], required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New directory for this fold; never reused')
    parser.add_argument('--study-source', type=Path, help='Evaluate an existing source fold and its stored predictions instead of training')
    a = parser.parse_args()
    import source_engine as e
    root = Path.cwd().resolve()
    a.project = str(root)
    count = len(e.manifest()['datasets'][a.dataset]['folds'])
    if not __debug__ or not 0 <= a.fold < count or (a.mode not in ('source','adapter','linear','lora','full') and a.dataset != 'SleepEDF'):
        parser.error('Invalid revision task, or assertions disabled')
    e.validate_project(root,e.manifest())
    inputs = json.loads((root/'revision/processed_inputs.json').read_text())
    for row in inputs[a.dataset] + json.loads((root/'revision/pretrained_inputs.json').read_text()):
        path=root/row['path']
        if not path.is_file() and row['path'].startswith('MOMENT-1-small-hf/'):
            continue
        if e.digest(path)!=row['sha256']:raise ValueError('Input hash mismatch: '+str(path))
    import torch
    if torch.cuda.device_count()!=1:parser.error('Expose one CUDA device')
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    a.smoke=False
    a.case_dir=str(out)
    if a.study_source is not None:
        import evaluate
        folder=a.study_source.resolve(strict=True)
        report=json.loads((folder/'case_report.json').read_text())
        if a.mode!='source' or report['status']!='FULL_SINGLE_FOLD_PASS' or report['dataset']!=a.dataset or report['mode']!='source' or report['fold_index_zero_based']!=a.fold or report['training']['seed']!=a.seed:
            raise ValueError('Not the requested full source fit')
        checkpoint=folder/'selected_checkpoint.pt'
        ck=report['training']['checkpoint']
        if ck['path']!=checkpoint.name or ck['sha256']!=e.digest(checkpoint) or ck['bytes']!=checkpoint.stat().st_size:
            raise ValueError('Checkpoint differs from recorded fit')
        record=dict(task=[a.dataset,'source',a.seed,a.fold],checkpoint_record=ck)
        evaluate.study(root,record,folder,out)
        return 0
    if a.mode=='adapter':
        import adapter_engine
        report=adapter_engine.run(root,out,a.fold,a.seed,a.dataset)
        e.write_json(out/'report.json',report)
        return 0
    if a.mode in ('source','linear','lora','full'):
        return e.case_run(a)
    import variants
    return variants.run(a,root,out)

if __name__=='__main__':
    sys.exit(main())
