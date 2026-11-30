# Sample from conditional models with classifier-free guidance (CFG)
# Logits = unconditional + guidance_scale * (conditional - unconditional).


import argparse
import math
from collections.abc import Sequence
import torch
from pathlib import Path
from protgen.metrics import write_sequences
from protgen.models import build_model
from protgen.data import FAMILIES
from protgen.data.first_token import condition_prefix


def load_model(run_name, out_dir="runs_conditional", device=None):
    """Rebuild a conditional run's best checkpoint."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(out_dir) / run_name / "best.pt", map_location=device)
    if checkpoint["model"] == "first_token_lstm" and "first_token" not in checkpoint:
        raise ValueError("first-token checkpoint is missing its token mapping")
    model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def sample_guided(model, num_samples, family_id=None, guidance_scale: float | Sequence[float] = 1.0, max_len=129,
                 temperature=1.0, device="cpu", first_token=None):
    """Generate with classifier-free guidance.
    
    guidance_scale = 0.0  → unconditional
    guidance_scale = 1.0  → conditional (normal)
    guidance_scale > 1.0  → boosted class signal
    """
    model.eval()
    
    PAD, BOS, EOS = 0, 1, 2
    # Initialize with <BOS>
    x = torch.full((num_samples, 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(num_samples, dtype=torch.bool, device=device)
    
    # Family labels
    if family_id is not None:
        y = torch.full((num_samples,), family_id, dtype=torch.long, device=device)
    
    for step in range(max_len - 1):
        with torch.no_grad():
            # Handle guidance_scale as constant or list
            if isinstance(guidance_scale, (int, float)):
                scale = guidance_scale
            elif hasattr(guidance_scale, '__iter__'):
                scale = guidance_scale[step % len(guidance_scale)]
            else:
                scale = guidance_scale
            
            if first_token is not None:
                token_args = (first_token["family_token_ids"], first_token["null_token_id"])
                if family_id is None or scale == 0.0:
                    unconditional = condition_prefix(x, None, *token_args)
                    logits = model(unconditional)[:, -1] / temperature
                else:
                    conditional = condition_prefix(x, y, *token_args)
                    logits_cond = model(conditional)[:, -1] / temperature
                    if scale == 1.0:
                        logits = logits_cond
                    else:
                        unconditional = condition_prefix(x, None, *token_args)
                        logits_uncond = model(unconditional)[:, -1] / temperature
                        logits = logits_uncond + scale * (logits_cond - logits_uncond)
            elif family_id is not None:
                # Conditional logits
                logits_cond = model(x, y=y)[:, -1] / temperature
                
                if scale != 1.0:
                    # Also compute unconditional for guidance
                    logits_uncond = model(x, y=None)[:, -1] / temperature
                    # Guidance formula: uncond + scale * (cond - uncond)
                    logits = logits_uncond + scale * (logits_cond - logits_uncond)
                else:
                    logits = logits_cond
            else:
                # Unconditional (no family guidance)
                logits = model(x, y=None)[:, -1] / temperature
            
            # Mask special tokens: never sample <PAD> or <BOS>
            logits[:, [PAD, BOS]] = float("-inf")
            if first_token is not None:
                logits[:, [*first_token["family_token_ids"], first_token["null_token_id"]]] = float("-inf")
            # First step: also don't sample <EOS>
            if step == 0:
                logits[:, EOS] = float("-inf")
            
            # Sample next token
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            nxt[done] = EOS
            
            x = torch.cat([x, nxt], dim=1)
            done |= nxt.squeeze(1) == EOS
            
            if done.all():
                break
    
    # Decode: strip <BOS> and stop at first <EOS>
    AA = "ACDEFGHIKLMNPQRSTVWY"
    idx_to_residue = {i: c for i, c in enumerate(AA, start=3)}
    
    def decode(tokens):
        out = []
        for token in tokens[1:]:  # skip <BOS>
            token = int(token)
            if token == EOS:
                break
            if token in idx_to_residue:
                out.append(idx_to_residue[token])
        return "".join(out)
    
    return [decode(row) for row in x.cpu()]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="folder name under runs_conditional/")
    p.add_argument("--family", type=int, default=None,
                  choices=[0, 1, 2],
                  help="which family to guide towards (0=AcyP, 1=HPr, 2=HU); default: unconditional")
    p.add_argument("--guidance", type=float, default=1.0,
                  help="guidance scale (0=uncond, 1=cond, >1=boosted)")
    p.add_argument("--scales", type=float, nargs="+", default=None,
                  help="generate a sweep over these scales into one CSV")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                  help="sampling seeds for a sweep (default: --seed)")
    p.add_argument("--num", type=int, default=256,
                  help="number of samples per setting")
    p.add_argument("--temperature", type=float, default=1.0,
                  help="sampling temperature")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None,
                  help="output CSV (defaults differ for single runs and sweeps)")
    args = p.parse_args()

    sweep = args.scales is not None or args.seeds is not None
    if sweep:
        if args.family is None:
            p.error("--family is required for a guidance sweep")
        scales = args.scales if args.scales is not None else [args.guidance]
        seeds = args.seeds if args.seeds is not None else [args.seed]
        if args.num < 1:
            p.error("--num must be positive")
        if any(not math.isfinite(scale) for scale in scales):
            p.error("--scales must contain finite values")
        if len(set(scales)) != len(scales) or len(set(seeds)) != len(seeds):
            p.error("duplicate scales or seeds would create duplicate sample IDs")

        family_name = FAMILIES[args.family]
        out_path = Path(args.out or f"results/sequences/{args.run}_cfg_{family_name}.csv")
        if out_path.exists():
            p.error(f"output already exists: {out_path}; choose a different --out")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, checkpoint = load_model(args.run, out_dir="runs_conditional", device=device)
        first_token = checkpoint.get("first_token")
        rows = []
        for seed in seeds:
            for scale in scales:
                torch.manual_seed(seed)
                seqs = sample_guided(model, num_samples=args.num, family_id=args.family,
                                     guidance_scale=scale, temperature=args.temperature, device=device,
                                     first_token=first_token)
                scale_name = "scale" if first_token is not None else "w"
                setting = f"cfg_{family_name}_{scale_name}{scale}_seed{seed}"
                rows.extend({
                    "id": f"{setting}_{i}", "setting": setting, "sequence": sequence,
                    "target_family": family_name, "guidance": scale, "w": scale - 1.0, "seed": seed,
                    "temperature": args.temperature, "truncated": len(sequence) == 128,
                } for i, sequence in enumerate(seqs))
                print(f"  {setting}: {len(seqs)} sequences", flush=True)

        out = write_sequences(out_path, rows)
        print(f"{len(rows)} sequences in {len(scales) * len(seeds)} settings -> {out}")
        return
    
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load model
    model, checkpoint = load_model(args.run, out_dir="runs_conditional", device=device)
    
    # Generate
    seqs = sample_guided(
        model,
        num_samples=args.num,
        family_id=args.family,
        guidance_scale=args.guidance,
        temperature=args.temperature,
        device=device,
        first_token=checkpoint.get("first_token"),
    )
    
    # Determine output file
    if args.out is None:
        family_str = f"_fam{args.family}" if args.family is not None else ""
        args.out = f"results/sequences/{args.run}_guid{args.guidance}{family_str}.csv"
    
    # Write CSV
    out = write_sequences(args.out, [{"sequence": s} for s in seqs])
    
    # Summary
    lengths = [len(s) for s in seqs]
    family_name = FAMILIES[args.family] if args.family is not None else "unconditional"
    print(f"{len(seqs)} sequences (family={family_name}, guidance={args.guidance})")
    print(f"  → {out}")
    print(f"length: {min(lengths)} / {sum(lengths) / len(lengths):.1f} / {max(lengths)}")


if __name__ == "__main__":
    main()
