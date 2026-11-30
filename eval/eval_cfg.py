# Compare CFG samples with each training family and validate the similarity proxy.


import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from protgen.data import FAMILIES
from protgen.metrics import NearestFinder, is_valid, read_sequences

ROOT = Path(__file__).resolve().parent.parent


def compare_families(sequences, finders):
    rows = []
    for sequence in sequences:
        scores = ([finders[family].nearest(sequence)[1] for family in FAMILIES]
                  if is_valid(sequence) else [np.nan] * len(FAMILIES))
        if not np.all(np.isfinite(scores)):
            closest = "unscorable"
        else:
            winners = np.flatnonzero(np.isclose(scores, max(scores), rtol=0, atol=1e-12))
            closest = FAMILIES[winners[0]] if len(winners) == 1 else "tie"
        rows.append({**dict(zip(FAMILIES, scores)), "closest": closest})
    return pd.DataFrame(rows, columns=[*FAMILIES, "closest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", required=True, help="sample CSV from phase3/generate_cfg.py")
    parser.add_argument("--out", help="output directory (default: results/eval/<csv name>)")
    args = parser.parse_args()

    samples = read_sequences(args.samples)
    if samples.empty or samples["id"].duplicated().any():
        parser.error("samples must contain at least one sequence and unique IDs")
    train = pd.read_csv(ROOT / "data" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "val.csv")
    finders = {
        family: NearestFinder(train.loc[train["family"] == family, "sequence"].tolist(), top_k=10)
        for family in FAMILIES
    }

    validation = pd.concat(
        [val[val["family"] == family].sample(n=30, random_state=42) for family in FAMILIES],
        ignore_index=True,
    )
    validation_scores = compare_families(validation["sequence"], finders)
    validation_scores["actual"] = validation["family"]
    validation_scores["correct"] = validation_scores["closest"] == validation_scores["actual"]
    print(f"Validation: {validation_scores['correct'].sum()}/{len(validation_scores)} correct",
          flush=True)

    scores = compare_families(samples["sequence"], finders)
    scores.insert(0, "id", samples["id"])
    scores["sequence"] = samples["sequence"]
    out = Path(args.out) if args.out else ROOT / "results" / "eval" / Path(args.samples).stem
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "family_scores.csv", index=False)
    validation_scores.to_csv(out / "family_validation.csv", index=False)
    print(f"Wrote {out / 'family_scores.csv'} and {out / 'family_validation.csv'}")


if __name__ == "__main__":
    main()
