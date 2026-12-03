# Score an evaluated CFG sweep with the Phase 2 judge

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from protgen.data.first_token import condition_prefix
from protgen.judge_metrics import cell_metrics, score_sequences, sequence_nll
from protgen.models import build_model
from protgen.training import load_head, resolve_device


class UnguidedCfg(torch.nn.Module):
    # the CFG generator's unconditional branch: the null first token replaces BOS
    def __init__(self, model, first_token):
        super().__init__()
        self.model = model
        self.first_token = first_token

    def forward(self, x):
        prefix = condition_prefix(x, None, self.first_token["family_token_ids"], self.first_token["null_token_id"])
        return self.model(prefix)


def join_evaluation(samples, evaluated):
    required_samples = {"id", "sequence", "target_family", "guidance", "seed"}
    required_eval = {"id", "sequence", "mean_plddt", "nearest_identity", "is_unique"}
    for frame, required, name in ((samples, required_samples, "samples"),
                                  (evaluated, required_eval, "evaluation")):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame.empty or frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{name} must have nonempty, unique IDs")
    merged = samples.merge(
        evaluated[["id", "sequence", "mean_plddt", "nearest_identity", "is_unique"]],
        on=["id", "sequence"], how="outer", validate="one_to_one", indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        raise ValueError("sample and evaluation IDs or sequences do not match")
    plddt = pd.to_numeric(merged["mean_plddt"], errors="coerce")
    if not (np.isfinite(plddt) & plddt.between(0, 100)).all():
        raise ValueError("evaluation has missing or invalid pLDDT values; finish folding first")
    if not np.isfinite(pd.to_numeric(merged["guidance"], errors="coerce")).all():
        raise ValueError("guidance must contain finite values")
    merged = merged.drop(columns="_merge")
    if "w" in merged:
        if not (merged["w"].sub(merged["guidance"] - 1.0).abs() < 1e-9).all():
            raise ValueError("w must equal guidance - 1")
    else:
        merged["w"] = merged["guidance"] - 1.0
    return merged


def summarize(scored):
    cells = cell_metrics(scored)
    keys = ["target_family", "w", "seed"]
    structure = scored.groupby(keys, as_index=False).agg(
        mean_plddt=("mean_plddt", "mean"),
        nearest_identity_median=("nearest_identity", "median"),
        frac_unique=("is_unique", "mean"),
    )
    cells = cells.merge(structure, on=keys, validate="one_to_one")
    metrics = ["mean_p_judge", "argmax_rate", "mean_plddt", "mean_length",
               "nearest_identity_median", "frac_unique"]
    if "truncated_rate" in cells:
        metrics.append("truncated_rate")
    if "mean_nll_theta" in cells:
        metrics.append("mean_nll_theta")
    grouped = cells.groupby(["target_family", "w"])[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    summary["n_seeds"] = grouped.size()
    sizes = cells.groupby(["target_family", "w"])["n"]
    summary["samples_per_seed_min"] = sizes.min()
    summary["samples_per_seed_max"] = sizes.max()
    return cells, summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--eval", required=True, help="folded eval.csv for the same samples")
    parser.add_argument("--out", required=True, help="directory for judge results")
    parser.add_argument("--judge", default="lstm_s0_head_judge_s7")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--cfg-run", default=None,
                        help="conditional run under runs_conditional/ whose unguided NLL is added as nll_theta")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    samples = pd.read_csv(args.samples, skip_blank_lines=False)
    evaluated = pd.read_csv(args.eval, skip_blank_lines=False)
    joined = join_evaluation(samples, evaluated)
    out = Path(args.out)
    paths = [out / name for name in ("judge_rows.csv", "judge_cells.csv", "judge_summary.csv")]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite judge results: {existing}")
    head, backbone, _ = load_head(args.judge, out_dir=args.runs, device=args.device)
    scored = score_sequences(joined, head, backbone, device=args.device)
    if args.cfg_run is not None:
        device = resolve_device(args.device)
        checkpoint = torch.load(Path("runs_conditional") / args.cfg_run / "best.pt", map_location=device)
        first_token = checkpoint.get("first_token")
        if first_token is None:
            raise ValueError(f"{args.cfg_run} has no first-token mapping; cannot compute its unguided NLL")
        model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
        model.load_state_dict(checkpoint["state_dict"])
        scored["nll_theta"] = sequence_nll(UnguidedCfg(model.to(device), first_token),
                                           scored["sequence"].astype(str).tolist(), device=device)
    cells, summary = summarize(scored)
    out.mkdir(parents=True, exist_ok=True)
    for frame, path in zip((scored, cells, summary), paths):
        frame.to_csv(path, index=False)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
