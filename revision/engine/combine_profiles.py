"""Combine five independently measured, matching efficiency panels (private output)."""
import argparse
import json
import math
from pathlib import Path


def combine(parts):
    combined = {}
    header = None
    for mode in ('linear', 'lora', 'full', 'adapter', 'source'):
        part = parts[mode]
        meta = {k: v for k, v in part.items() if k != 'measurements'}
        if header is None:
            header = meta
        vals = part['measurements']
        if meta != header or set(vals) != ({'source', 'STSA'} if mode == 'source' else {mode}):
            raise ValueError('mixed method, panel or profile metadata: ' + mode)
        if any(len(v['wall_seconds']) != 20 or not all(math.isfinite(t) and t > 0 for t in v['wall_seconds'])
               for v in vals.values()):
            raise ValueError('incomplete or invalid timed panel: ' + mode)
        combined.update(vals)
    return dict(header, measurements=combined)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    modes = ('linear', 'lora', 'full', 'adapter', 'source')
    for mode in modes:
        args.add_argument('--' + mode, type=Path, required=True, metavar='JSON')
    args.add_argument('--out', type=Path, required=True, help='New JSON file to create')
    a = args.parse_args()
    report = combine({m: json.loads(getattr(a, m).read_bytes()) for m in modes})
    with a.out.open('x', encoding='utf-8') as fp:
        json.dump(report, fp, allow_nan=False)
