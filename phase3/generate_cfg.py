"""Sample from conditional models with classifier-free guidance (CFG).

    uv run python phase3/generate_cfg.py --run conditional_gru --guidance 1.0
    uv run python phase3/generate_cfg.py --run conditional_transformer --guidance 2.0 --out results/sequences/transformer_guid2.csv
    uv run python phase3/generate_cfg.py --run conditional_gru --family 0 --guidance 1.5

Logits = unconditional + guidance_scale * (conditional - unconditional).
"""

import argparse
import torch
from pathlib import Path
from protgen.metrics import write_sequences
from protgen.models import build_model
from protgen.data import ProteinDataset, FAMILIES


def load_model(run_name, out_dir="runs_conditional", device=None):
    """Rebuild a conditional run's best checkpoint."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(out_dir) / run_name / "best.pt", map_location=device)
    model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def sample_guided(model, num_samples, family_id=None, guidance_scale=1.0, max_len=129, 
                 temperature=1.0, device="cpu"):
    """Generate with classifier-free guidance.
    
    guidance_scale = 0.0  → unconditional
    guidance_scale = 1.0  → conditional (normal)
    guidance_scale > 1.0  → boosted class signal
    """
    model.eval()
    
    PAD, BOS, EOS = 0, 1, 2
    RESIDUE_IDS = set(range(3, 23))
    
    # Initialize with <BOS>
    x = torch.full((num_samples, 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(num_samples, dtype=torch.bool, device=device)
    
    # Family labels
    if family_id is not None:
        y = torch.full((num_samples,), family_id, dtype=torch.long, device=device)
    
    for step in range(max_len - 1):
        with torch.no_grad():
            # Handle guidance_scale as constant or list
            if hasattr(guidance_scale, '__iter__'):
                scale = guidance_scale[step % len(guidance_scale)]
            else:
                scale = guidance_scale
            
            if family_id is not None:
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
                  help="which family to guide towards (0=AcyP, 1=HPr, 2=HU); default: random")
    p.add_argument("--guidance", type=float, default=1.0,
                  help="guidance scale (0=uncond, 1=cond, >1=boosted)")
    p.add_argument("--num", type=int, default=256,
                  help="number of samples to generate")
    p.add_argument("--temperature", type=float, default=1.0,
                  help="sampling temperature")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None,
                  help="output CSV (default: results/sequences/<run>_guid<guidance>.csv)")
    args = p.parse_args()
    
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
        device=device
    )
    
    # Determine output file
    if args.out is None:
        family_str = f"_fam{args.family}" if args.family is not None else ""
        args.out = f"results/sequences/{args.run}_guid{args.guidance}{family_str}.csv"
    
    # Write CSV
    out = write_sequences(args.out, [{"sequence": s} for s in seqs])
    
    # Summary
    lengths = [len(s) for s in seqs]
    family_name = FAMILIES[args.family] if args.family is not None else "random"
    print(f"{len(seqs)} sequences (family={family_name}, guidance={args.guidance})")
    print(f"  → {out}")
    print(f"length: {min(lengths)} / {sum(lengths) / len(lengths):.1f} / {max(lengths)}")


if __name__ == "__main__":
    main()
