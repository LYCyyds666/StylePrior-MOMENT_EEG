"""Run one explicitly selected fold from the repository root (Linux/CUDA)."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['APAVA','SleepEDF','REFED'], required=True)
    parser.add_argument('--mode', choices=['source','adapter','linear','lora','full','no_affine','no_hse','no_affine_hse','dense_no_hse','source_2ch'], required=True)
    parser.add_argument('--seed', type=int, choices=[2025,2026,2027], required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New directory for this fold; never reused')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--study-source', type=Path, help='Study an existing source fit; no training')
    action.add_argument('--profile-fit', type=Path, help='Profile one existing method on an otherwise idle GPU, seed 2025 fold 0')
    action.add_argument('--make-reference', type=Path, help='Produce an independent same-device reference for an exact historical source fit')
    parser.add_argument('--current-device-reference', type=Path, help='Use a prior --make-reference output for supplementary study/profile; never replaces the historical gate')
    a = parser.parse_args()
    if (a.current_device_reference is not None and a.study_source is None and a.profile_fit is None):
        parser.error('--current-device-reference needs --study-source or --profile-fit')
    if a.study_source is not None and a.mode != 'source':
        parser.error('--study-source needs --mode source')
    if a.profile_fit is not None and ((a.seed, a.fold) != (2025, 0) or a.mode not in ('source','adapter','linear','lora','full')):
        parser.error('The efficiency panel is limited to the five main methods, seed 2025 fold 0')
    if (a.make_reference is not None or a.current_device_reference is not None) and (a.mode, a.seed, a.fold) != ('source', 2025, 0):
        parser.error('The supplementary replay protocol applies only to the three seed 2025 fold 0 source fits')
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
    fit = a.study_source or a.profile_fit or a.make_reference
    if fit is not None:
        import evaluate
        import replay_endpoints as endpoints
        folder = fit.resolve(strict=True)
        task = (a.dataset, a.mode, a.seed, a.fold)
        record = endpoints.fit_record(task, folder)
        if a.make_reference is not None or a.current_device_reference is not None:
            endpoints.check_archive(root,record,folder)
        if a.make_reference is not None:
            endpoints.reference(root,record,folder,out)
            return 0
        gate = (endpoints.independent_replay(record,folder,a.current_device_reference.resolve(strict=True),out)
                if a.current_device_reference is not None else contextlib.nullcontext())
        with gate:
            if a.profile_fit is not None:
                evaluate.profile(root,a.dataset,{task:record},{task:folder},out,a.mode)
            else:
                # All three 2025 fold-1 studies were the independent STSA pilot
                # after the historical fold-0 holds; fold 0 is checked in study().
                os.environ['STYLEPRIOR_REFERENCE'] = '1' if (a.seed, a.fold) == (2025, 1) else '0'
                evaluate.study(root,record,folder,out)
                if a.current_device_reference is not None:
                    endpoints.require(evaluate.js(out/'details.json')['original_reference']['samples'] == 128,
                                      'original STSA reference not validated')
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
