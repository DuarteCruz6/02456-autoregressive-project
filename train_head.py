"""
Train one family-prediction head on a frozen generator.

    uv run python train_head.py --backbone lstm_s0
    uv run python train_head.py --backbone lstm_s0 --kind mlp --seed 1
    uv run python train_head.py --backbone lstm_s0 --kind mlp --seed 7 --run-name lstm_s0_head_judge_s7
    uv run python train_head.py --composition-baseline

The backbone named by the flag --backbone is loaded from <out-dir>/<backbone>/best.pt. It is frozen and
never updated, so theta stays on a subset of phi and every phase1 number keeps describing the checkpoint saved
on disk. The head is trained on every prfix position t in [1,L]. It picks the checkpoint with the lowest validation loss
since the test split is not touched here.
"""

import argparse
from pathlib import Path

from protgen.models import HEAD_KINDS
from protgen.predictor_metrics import composition_baseline
from protgen.training import HEAD_DEFAULTS, default_head_run_name, load_splits, train_head

BASELINE_OUT = "results/predictor/composition_baseline.csv"

def run_baseline(data_dir: str, out_path: str, seed: int) -> None:
    # fit and write the composition baseline, on the same split the heads use
    train, val = load_splits(data_dir, splits=("train", "val"))
    print(f"composition baseline: multinomial logistic regression on 20-d residue frequencies,"
          f" one model per prefix bin, seed {seed}")
    print(f"  fitted on train ({len(train)} sequences), scored on val ({len(val)} sequences)")
    table = composition_baseline(train, val, seed=seed)

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    chance = 1.0 / len(train.fam_to_idx)
    full = table.loc[table["bin"] == "full"].iloc[0]
    print(f"-> {path}")
    print(f"  full-sequence val accuracy {full['accuracy']:.4f}"
          f" (chance {chance:.4f}, 1 fit, split=val)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", default=None, help="frozen generator: a folder under --out-dir holding best.pt")
    p.add_argument("--kind", default=HEAD_DEFAULTS["kind"], choices=list(HEAD_KINDS))
    p.add_argument("--epochs", type=int, default=HEAD_DEFAULTS["epochs"])
    p.add_argument("--batch-size", type=int, default=HEAD_DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=HEAD_DEFAULTS["lr"])
    p.add_argument("--dropout", type=float, default=HEAD_DEFAULTS["dropout"], help="mlp head only; the linear head has no dropout layer")
    p.add_argument("--seed", type=int, default=HEAD_DEFAULTS["seed"], help="seeds the head's initialisation AND the training data order")
    p.add_argument("--run-name", default=None, help="output folder (default: <backbone>_head_<kind>_s<seed>)")
    p.add_argument("--out-dir", default="runs", help="where runs/ lives")
    p.add_argument("--data-dir", default="data", help="where the split manifests live")
    p.add_argument("--device", default=None, help="default: cuda -> mps -> cpu")
    p.add_argument("--composition-baseline", action="store_true", help="fit the non-deep baseline instead of a head, and exit")
    p.add_argument("--baseline-out", default=BASELINE_OUT)
    args = p.parse_args()

    if args.composition_baseline:
        run_baseline(args.data_dir, args.baseline_out, args.seed)
        return

    if args.backbone is None:
        p.error("--backbone is required unless --composition-baseline is given")

    run_name = args.run_name or default_head_run_name(args.backbone, args.kind, args.seed)
    splits = load_splits(args.data_dir, splits=("train", "val"))
    result = train_head(run_name, backbone_run=args.backbone, splits=splits,
                        out_dir=args.out_dir, kind=args.kind, epochs=args.epochs, lr=args.lr,
                        dropout=args.dropout, seed=args.seed, batch_size=args.batch_size,
                        device=args.device)

    out = Path(args.out_dir) / run_name
    chance = 1.0 / len(splits[0].fam_to_idx)
    print(f"-> {out / 'head.pt'}, {out / 'history.csv'}")
    print(f"  {result['run']} on frozen {result['backbone_run']}:"
          f" best val loss {result['best_val_loss']:.4f} at epoch {result['best_epoch']}"
          f"  (split=val, 1 seed [{args.seed}], chance accuracy {chance:.4f})")


if __name__ == "__main__":
    main()
