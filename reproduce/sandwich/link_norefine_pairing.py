"""Run norefine_v1's pairing check: every dataset's AdamW fit (epochs and best epoch) must
equal core_v1's fit of the same dataset, which differs only in the step after AdamW.

    python reproduce/sandwich/link_norefine_pairing.py [--root output/sandwich/link_update]

Streams both runs' records.jsonl; prints the counts and exits non-zero on any mismatch.
"""
import argparse
import json
import sys
from pathlib import Path

SUFFIX = '_adam_exact_gamma'


def fits(path, keep=None):
    out = {}
    with open(path) as stream:
        for line in stream:
            r = json.loads(line)
            if keep is not None and r['cell_id'] not in keep:
                continue
            out[(r['cell_id'].removesuffix(SUFFIX), r['seed'])] = (
                r.get('fit_status'), r.get('epochs'), r.get('best_epoch'))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/sandwich/link_update')
    args = parser.parse_args(argv)
    root = Path(args.root)
    norefine = fits(root/'norefine_v1'/'records.jsonl')
    core = fits(root/'core_v1'/'records.jsonl', keep={cell for cell, _ in norefine})
    missing = [k for k in norefine if k not in core]
    differ = [k for k in norefine if k in core and norefine[k] != core[k]]
    failed = sum(v[0] != 'ok' for v in norefine.values())
    print(json.dumps(dict(datasets=len(norefine), matched=len(norefine)-len(missing)-len(differ),
                          not_in_core_v1=len(missing), differ=len(differ), fit_failed=failed,
                          examples=[[k, norefine[k], core.get(k)] for k in (missing+differ)[:10]])))
    return 1 if missing or differ or len(norefine) != 27000 else 0


if __name__ == '__main__':
    sys.exit(main())
