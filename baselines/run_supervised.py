#!/usr/bin/env python3
"""Train and evaluate iBVPNet on the dataset cache.

Usage — train
-------------
python baselines/run_supervised.py train \
    --cache /path/to/cache.npz \
    --frames 300 \
    --epochs 50 \
    --batch-size 8 \
    --lr 1e-3 \
    --val-split 0.2 \
    --ckpt-dir checkpoints/ibvpnet

Usage — test (load existing checkpoint)
----------------------------------------
python baselines/run_supervised.py test \
    --cache /path/to/cache.npz \
    --frames 300 \
    --ckpt checkpoints/ibvpnet/best.pt

Usage — train + test in one command
-------------------------------------
python baselines/run_supervised.py train \
    --cache /path/to/cache.npz \
    --frames 300 \
    --test-after-train
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from baselines.dataset import BaselineDataset
from baselines.trainer import iBVPNetTrainer


# ------------------------------------------------------------------ #
# Collate                                                             #
# ------------------------------------------------------------------ #

def _collate(batch: list[dict]) -> dict:
    """Stack list-of-dicts into a batched dict, keeping string fields as lists."""
    keys = batch[0].keys()
    out  = {}
    for k in keys:
        vals = [b[k] for b in batch]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals)
        elif isinstance(vals[0], bool):
            out[k] = torch.tensor(vals, dtype=torch.bool)
        else:
            out[k] = vals          # list of strings, etc.
    return out


# ------------------------------------------------------------------ #
# Sub-commands                                                        #
# ------------------------------------------------------------------ #

def cmd_train(args: argparse.Namespace) -> None:
    dataset = BaselineDataset(
        cache_path=args.cache,
        subjects=args.subjects,
        sessions=args.sessions,
        target_size=tuple(args.target_size) if args.target_size else None,
    )

    if len(dataset) == 0:
        print("No samples found.  Check --cache / --subjects / --sessions.")
        sys.exit(1)

    # Train / val split
    val_n   = max(1, int(len(dataset) * args.val_split))
    train_n = len(dataset) - val_n
    train_ds, val_ds = random_split(
        dataset, [train_n, val_n],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=_collate, num_workers=args.workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=_collate, num_workers=args.workers)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    trainer = iBVPNetTrainer(
        frames=args.frames,
        in_channels=args.in_channels,
        lr=args.lr,
        ckpt_dir=args.ckpt_dir,
    )

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        patience=args.patience,
    )

    # Optionally run test right after training
    if args.test_after_train:
        args.ckpt = str(Path(args.ckpt_dir) / 'best.pt')
        _run_test(trainer, dataset, args)


def cmd_test(args: argparse.Namespace) -> None:
    dataset = BaselineDataset(
        cache_path=args.cache,
        subjects=args.subjects,
        sessions=args.sessions,
        target_size=tuple(args.target_size) if args.target_size else None,
    )

    if len(dataset) == 0:
        print("No samples found.")
        sys.exit(1)

    trainer = iBVPNetTrainer(
        frames=args.frames,
        in_channels=args.in_channels,
        ckpt_dir=Path(args.ckpt).parent,
    )
    trainer.load_checkpoint(args.ckpt)
    _run_test(trainer, dataset, args)


def _run_test(trainer: iBVPNetTrainer, dataset: BaselineDataset,
              args: argparse.Namespace) -> None:
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, collate_fn=_collate, num_workers=args.workers)
    metrics = trainer.test(loader)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"Results saved to {out}")


# ------------------------------------------------------------------ #
# Argument parsing                                                    #
# ------------------------------------------------------------------ #

def _common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--cache',       required=True, help='Path to dataset-level .npz cache')
    p.add_argument('--frames',      type=int, default=300, help='Temporal window length')
    p.add_argument('--in-channels', type=int, default=1,   help='Input channels (1=IR)')
    p.add_argument('--batch-size',  type=int, default=8)
    p.add_argument('--workers',     type=int, default=4,   help='DataLoader workers')
    p.add_argument('--subjects',    nargs='+', default=None)
    p.add_argument('--sessions',    nargs='+', default=None)
    p.add_argument('--target-size', nargs=2,   type=int, default=None, metavar=('H', 'W'))
    p.add_argument('--output',      default=None, help='JSON file to save results')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Train / evaluate iBVPNet on the global dataset cache.')
    sub = parser.add_subparsers(dest='command', required=True)

    # --- train ---
    p_train = sub.add_parser('train')
    _common_args(p_train)
    p_train.add_argument('--epochs',           type=int,   default=50)
    p_train.add_argument('--lr',               type=float, default=1e-3)
    p_train.add_argument('--val-split',        type=float, default=0.2,
                         help='Fraction of data used for validation')
    p_train.add_argument('--patience',         type=int,   default=10)
    p_train.add_argument('--ckpt-dir',         default='checkpoints/ibvpnet')
    p_train.add_argument('--test-after-train', action='store_true',
                         help='Run test on full dataset after training finishes')

    # --- test ---
    p_test = sub.add_parser('test')
    _common_args(p_test)
    p_test.add_argument('--ckpt', required=True, help='Path to checkpoint .pt file')

    return parser.parse_args()


# ------------------------------------------------------------------ #

def main() -> None:
    args = parse_args()
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'test':
        cmd_test(args)


if __name__ == '__main__':
    main()
