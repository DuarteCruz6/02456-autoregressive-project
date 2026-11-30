"""
held-out proteins of one family as a control set for guided generation

    uv run python eval/make_family_control.py --family HU --num 256
    uv run python eval/eval.py --samples results/sequences/control_real_HU.csv

reads test.csv, keeps the rows whose family is --family, draws --num of them with --seed and
writes control_real_<family>.csv so that eval.py scores it on the same code path as every other set
"""

import argparse
import random
from pathlib import Path

from protgen.data import FAMILIES
from protgen.metrics import read_sequences, write_sequences

ROOT = Path(__file__).resolve().parent.parent

# same default as the generated sets and as phase1's two controls
DEFAULT_NUM = 256


def family_rows(split_path, family, num, seed=0):
    # num sample rows drawn from the family rows of csv
    table = read_sequences(split_path)
    if "family" not in table.columns:
        raise ValueError(f"{split_path} has no `family` column; its columns are "
                         f"{', '.join(table.columns)}")
    pool = table[table["family"].astype(str).str.strip() == family]
    if len(pool) < num:
        raise ValueError(f"{split_path} has {len(pool)} {family} rows, fewer than the {num} asked "
                         f"for; a short control set is not comparable with a {num}-row generated "
                         f"set on the metrics that depend on set size")

    chosen = random.Random(seed).sample(list(pool["sequence"]), num)
    setting = f"control_real_{family}"
    return [{"id": f"real_{family}_{i}", "setting": setting, "sequence": sequence, "family": family}
            for i, sequence in enumerate(chosen)
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=list(FAMILIES), help="the one family this control is the ceiling for")
    parser.add_argument("--out", default=str(ROOT / "results/sequences"),
                        help="directory for the CSV (default: results/sequences, beside the "
                             "generated samples and the other two controls)")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test",
                        help="the split the control is drawn from (default: test, the held-out "
                             "proteins no model trained on, as make_controls.py does)")
    parser.add_argument("--num", type=int, default=DEFAULT_NUM,
                        help=f"proteins in the control; match the number of generated samples "
                             f"(default: {DEFAULT_NUM})")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    split = ROOT / "data" / f"{args.split}.csv"
    try:
        rows = family_rows(split, args.family, args.num, seed=args.seed)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))

    path = write_sequences(Path(args.out) / f"control_real_{args.family}.csv", rows)
    print(f"wrote {len(rows)} real {args.family} proteins from {args.split} (seed {args.seed}) to {path}")


if __name__ == "__main__":
    main()
