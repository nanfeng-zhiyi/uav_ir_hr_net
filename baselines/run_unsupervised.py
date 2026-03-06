#!/usr/bin/env python3
"""Evaluate unsupervised (signal-processing) rPPG baselines on the dataset cache.

Usage
-----
# Run one method:
python baselines/run_unsupervised.py --cache /path/to/cache.npz --method ir_fft

# Run all methods:
python baselines/run_unsupervised.py --cache /path/to/cache.npz --method all

# Filter subjects / sessions:
python baselines/run_unsupervised.py --cache /path/to/cache.npz --method green \
    --subjects p01 p02 --sessions s1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Project root on path so `from baselines...` and `from config...` both work.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from baselines.unsupervised import GREEN, ICA_POH, OMIT, IR_MEAN_FFT, IR_DIFF
from baselines.dataset import BaselineDataset
from baselines.evaluate import evaluate_baseline, print_metrics

# ------------------------------------------------------------------ #
# Available methods                                                   #
# ------------------------------------------------------------------ #

_METHODS: dict[str, type] = {
    'green':   GREEN,
    'ica':     ICA_POH,
    'omit':    OMIT,
    'ir_fft':  IR_MEAN_FFT,
    'ir_diff': IR_DIFF,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Evaluate unsupervised rPPG baselines on the global dataset cache.')
    p.add_argument('--cache', required=True,
                   help='Path to dataset-level .npz cache file')
    p.add_argument('--method', required=True,
                   choices=list(_METHODS) + ['all'],
                   help='Method name or "all"')
    p.add_argument('--fps',    type=float, default=30.0, help='Frame rate (Hz)')
    p.add_argument('--hr-min', type=float, default=42.0, help='Min HR (bpm)')
    p.add_argument('--hr-max', type=float, default=180.0, help='Max HR (bpm)')
    p.add_argument('--subjects', nargs='+', default=None)
    p.add_argument('--sessions',  nargs='+', default=None)
    p.add_argument('--target-size', nargs=2, type=int, default=None,
                   metavar=('H', 'W'), help='Resize frames, e.g. 64 64')
    p.add_argument('--output', default=None,
                   help='Optional JSON file to save results')
    return p.parse_args()


# ------------------------------------------------------------------ #
# Main                                                                #
# ------------------------------------------------------------------ #

def run_method(name: str, args: argparse.Namespace, dataset: BaselineDataset) -> dict:
    method = _METHODS[name](fps=args.fps, hr_min=args.hr_min, hr_max=args.hr_max)
    metrics = evaluate_baseline(
        method=method, dataset=dataset,
        fps=args.fps, hr_min=args.hr_min, hr_max=args.hr_max,
    )
    print_metrics(name.upper(), metrics)
    return metrics


def main() -> None:
    args = parse_args()

    target_size = tuple(args.target_size) if args.target_size else None
    dataset = BaselineDataset(
        cache_path=args.cache,
        subjects=args.subjects,
        sessions=args.sessions,
        target_size=target_size,
    )

    if len(dataset) == 0:
        print("No samples found. Check --cache / --subjects / --sessions.")
        sys.exit(1)

    names = list(_METHODS) if args.method == 'all' else [args.method]
    all_results: dict[str, dict] = {}

    for name in names:
        all_results[name] = run_method(name, args, dataset)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"Results saved to {out_path}")


if __name__ == '__main__':
    main()
