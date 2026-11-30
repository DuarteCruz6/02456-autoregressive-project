"""Training loop, imported by both train.py and the notebooks so they run the same code.

    splits = load_splits()                  # tokenising takes a moment, so do it once
    result = train_model("gru", splits=splits, epochs=30, lr=1e-3)
"""

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models import FamilyHead, build_model, head_loss, valid_positions

DEFAULTS = dict(epochs=30, batch_size=64, lr=1e-3, dropout=0.1, hidden_dim=256,
                num_layers=2, num_heads=4, context=3, seed=0)

HEAD_DEFAULTS = dict(kind="linear", epochs=20, lr=1e-3, dropout=0.1, seed=0, batch_size=64)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    # idk which device hpc has, we should remove this later
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    # seed every global random number generator that a run draws from
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def default_run_name(name: str, seed: int) -> str:
    # adds a suffix with the seed in case one was set to the folder name
    return name if seed == DEFAULTS["seed"] else f"{name}_s{seed}"


def default_head_run_name(backbone_run: str, kind: str, seed: int) -> str:
    return f"{backbone_run}_head_{kind}_s{seed}"


def model_kwargs(name, *, hidden_dim, num_layers, dropout, num_heads, context, **ignored):
    """Translate the flat hyperparameters into each model's constructor arguments."""
    if name == "mlp":
        return dict(context=context, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if name == "transformer":
        return dict(d_model=hidden_dim, num_heads=num_heads, num_layers=num_layers, dropout=dropout)
    return dict(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)


def run_epoch(model, loader, device, optimizer=None):
    """One pass over the data; trains if given an optimizer. Returns mean NLL per token."""
    training = optimizer is not None
    model.train(training)
    total_nll, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, target, _, _ in loader:
            x, target = x.to(device), target.to(device)
            logits = model(x)
            # reduction="sum": batches hold different numbers of real tokens, so the per-token
            # mean has to be taken over the whole epoch
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                   ignore_index=IGNORE_INDEX, reduction="sum")
            n_tokens = int((target != IGNORE_INDEX).sum())
            if training:
                optimizer.zero_grad()
                (loss / n_tokens).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # the vanilla RNN needs it
                optimizer.step()
            total_nll += loss.item()
            total_tokens += n_tokens
    return total_nll / total_tokens


def load_model(run_name, out_dir="runs", device=None):
    """Rebuild a run's best checkpoint. Returns (model in eval mode, checkpoint dict)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(out_dir) / run_name / "best.pt", map_location=device)
    model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def load_results(out_dir="runs"):
    """Read finished runs back, in the same shape train_model returns.

    Lets the notebooks report runs trained elsewhere (hpc/train.sh, say) without retraining.
    """
    results = []
    for path in sorted(Path(out_dir).glob("*/best.pt")):
        checkpoint = torch.load(path, map_location="cpu")
        model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
        results.append(dict(
            run=path.parent.name, model=checkpoint["model"],
            params=sum(p.numel() for p in model.parameters()),
            best_val_nll=checkpoint["val_nll"], best_val_ppl=math.exp(checkpoint["val_nll"]),
            best_epoch=checkpoint["epoch"],
            history=pd.read_csv(path.parent / "history.csv"),
            **checkpoint.get("config", {}),
        ))
    return results


def load_splits(data_dir="data", splits: tuple[str, ...] = ("train", "val")) -> tuple[ProteinDataset, ...]:

    data_dir = Path(data_dir)
    return tuple(ProteinDataset(data_dir / f"{split}.csv") for split in splits)


def train_model(name, *, splits=None, run_name=None, out_dir="runs", device=None, log=print, **hp):
    """Train one configuration. Any of DEFAULTS can be overridden by keyword.

    Writes <out_dir>/<run_name>/best.pt and history.csv. Returns a dict with the config, the
    parameter count, the best validation loss, and `history` as a DataFrame.
    """
    config = {**DEFAULTS, **hp}
    unknown = set(hp) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown hyperparameter(s): {sorted(unknown)}")

    run_name = run_name or default_run_name(name, config["seed"])
    out = Path(out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(config["seed"])

    train_data, val_data = splits or load_splits()
    
    shuffle_rng = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, generator=shuffle_rng)
    val_loader = DataLoader(val_data, batch_size=256)

    kwargs = model_kwargs(name, **config)
    model = build_model(name, train_data.vocab_size, **kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{run_name}: {name} {kwargs}")
    log(f"  {n_params:,} parameters on {device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    best_val, best_epoch, history = math.inf, 0, []
    for epoch in range(1, config["epochs"] + 1):
        train_nll = run_epoch(model, train_loader, device, optimizer)
        val_nll = run_epoch(model, val_loader, device)
        history.append(dict(epoch=epoch, train_nll=train_nll, val_nll=val_nll,
                            train_ppl=math.exp(train_nll), val_ppl=math.exp(val_nll)))
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        improved = val_nll < best_val
        log(f"  epoch {epoch:3d} | train {train_nll:.4f} (ppl {math.exp(train_nll):5.2f})"
            f" | val {val_nll:.4f} (ppl {math.exp(val_nll):5.2f})" + ("  *" if improved else ""))
        if improved:
            best_val, best_epoch = val_nll, epoch
            # store enough to rebuild the model and to report the run without retraining it
            torch.save(dict(model=name, kwargs=kwargs, vocab_size=train_data.vocab_size,
                            state_dict=model.state_dict(), epoch=epoch, val_nll=val_nll,
                            config=config),
                       out / "best.pt")

    log(f"  best val {best_val:.4f} (ppl {math.exp(best_val):.2f}) at epoch {best_epoch}")
    return dict(run=run_name, model=name, params=n_params, best_val_nll=best_val,
                best_val_ppl=math.exp(best_val), best_epoch=best_epoch,
                history=pd.DataFrame(history), **config)


def _check_frozen(head: FamilyHead, backbone: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    # theta subset of phi
    leaky = [n for n, p in backbone.named_parameters() if p.requires_grad]
    if leaky:
        raise ValueError(f"backbone is not frozen: {len(leaky)} parameter(s) require grad, "
                         f"first is {leaky[0]!r}; call .requires_grad_(False)")
    allowed = {id(p) for p in head.parameters()}
    foreign = sum(1 for group in optimizer.param_groups
                  for p in group["params"] if id(p) not in allowed)
    if foreign:
        raise ValueError(f"optimizer holds {foreign} parameter(s) that are not the head's")


def run_head_epoch(head: FamilyHead, backbone: torch.nn.Module, loader: DataLoader,
                   device: str | torch.device, optimizer: torch.optim.Optimizer | None = None
                   ) -> tuple[float, float]:
    # does one pass and returns (mean CE per valid position, accuracy over valid positions)
    training = optimizer is not None
    was_training = head.training
    head.train(training)
    backbone.eval()
    if training:
        _check_frozen(head, backbone, optimizer)

    total_loss, total_correct, total_valid = 0.0, 0, 0
    # inference_mode for validation; enable_grad for training
    outer = torch.enable_grad() if training else torch.inference_mode()
    try:
        with outer:
            for x, _target, y, length in loader:
                x, y = x.to(device), y.to(device)
                length = length.to(device)
                with torch.no_grad():
                    h = backbone.features(x)                      # (B, T, H)
                logits = head(h)                                  # (B, T, C)
                loss, n_valid = head_loss(logits, y, length)
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    optimizer.step()
                valid = valid_positions(length, logits.size(1)) # (B, T) bool
                correct = ((logits.argmax(-1) == y.unsqueeze(1)) & valid).sum()
                n = int(n_valid)
                total_loss += loss.item() * n  # back to a sum, so the epoch mean is per-position
                total_correct += int(correct)
                total_valid += n
    finally:
        head.train(was_training)
    return total_loss / total_valid, total_correct / total_valid


def head_full_accuracy(head: FamilyHead, backbone: torch.nn.Module, loader: DataLoader,
                       device: str | torch.device) -> float:
    # the PDF says for accuracy at t = L only
    was_training = head.training
    head.train(False)
    backbone.eval()
    correct, total = 0, 0
    try:
        with torch.inference_mode():
            for x, _target, y, length in loader:
                x, y = x.to(device), y.to(device)
                length = length.to(device)
                logits = head(backbone.features(x)) # (B, T, C)
                at_l = logits.gather(
                    1, length.view(-1, 1, 1).expand(-1, 1, logits.size(-1))).squeeze(1)  # (B, C)
                correct += int((at_l.argmax(-1) == y).sum())
                total += int(y.numel())
    finally:
        head.train(was_training)
    return correct / total


def train_head(run_name: str, *, backbone_run: str, splits=None, out_dir: str = "runs",
               kind: str = "linear", epochs: int = HEAD_DEFAULTS["epochs"],
               lr: float = HEAD_DEFAULTS["lr"], dropout: float = HEAD_DEFAULTS["dropout"],
               seed: int = HEAD_DEFAULTS["seed"], batch_size: int = HEAD_DEFAULTS["batch_size"],
               device=None, log=print) -> dict:
    # freeze <out_dir>/<backbone_run>/best.pt and train a FamilyHead on top of it

    config = dict(kind=kind, epochs=epochs, lr=lr, dropout=dropout, seed=seed,
                  batch_size=batch_size)
    out = Path(out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    seed_everything(config["seed"])

    train_data, val_data = (splits or load_splits())[:2]
    shuffle_rng = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                              generator=shuffle_rng)
    val_loader = DataLoader(val_data, batch_size=256)

    backbone, backbone_ckpt = load_model(backbone_run, out_dir=out_dir, device=device)
    backbone.requires_grad_(False).eval() # theta is frozen and stays in eval()

    kwargs = dict(hidden_size=backbone.hidden_size, num_classes=len(train_data.fam_to_idx),
                  kind=config["kind"], dropout=config["dropout"])
    head = FamilyHead(**kwargs).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    log(f"{run_name}: {config['kind']} head on frozen {backbone_run} ({backbone_ckpt['model']})")
    log(f"  {n_params:,} head parameters on {device}; backbone frozen "
        f"({sum(p.numel() for p in backbone.parameters()):,} parameters)")

    optimizer = torch.optim.Adam(head.parameters(), lr=config["lr"])
    best_val, best_epoch, history = math.inf, 0, []
    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_acc = run_head_epoch(head, backbone, train_loader, device, optimizer)
        val_loss, val_acc = run_head_epoch(head, backbone, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        improved = val_loss < best_val
        log(f"  epoch {epoch:3d} | train {train_loss:.4f} (acc {train_acc:.3f})"
            f" | val {val_loss:.4f} (acc {val_acc:.3f})" + ("  *" if improved else ""))
        if improved:
            best_val, best_epoch = val_loss, epoch
            torch.save(dict(
                kind="family_head", # so a mis-pointed load fails loudly instead of oddly
                head=config["kind"], kwargs=kwargs, backbone_run=backbone_run,
                backbone_val_nll=backbone_ckpt["val_nll"], state_dict=head.state_dict(),
                epoch=epoch, val_loss=val_loss,
                val_acc_full=head_full_accuracy(head, backbone, val_loader, device),
                val_acc_mean_over_positions=val_acc, config=config),
                out / "head.pt")

    log(f" best val loss {best_val:.4f} at epoch {best_epoch}")
    return dict(run=run_name, backbone_run=backbone_run, params=n_params, best_val_loss=best_val,
                best_epoch=best_epoch, history=pd.DataFrame(history), **config)


def load_head(run_name: str, out_dir: str = "runs", device=None) -> tuple[FamilyHead, torch.nn.Module, dict]:
    device = resolve_device(device)
    checkpoint = torch.load(Path(out_dir) / run_name / "head.pt", map_location=device, weights_only=True)
    if checkpoint.get("kind") != "family_head":
        raise ValueError(f"{run_name}/head.pt is not a family_head checkpoint "
                         f"(kind={checkpoint.get('kind')!r})")
    head = FamilyHead(**checkpoint["kwargs"])
    head.load_state_dict(checkpoint["state_dict"])
    backbone, _ = load_model(checkpoint["backbone_run"], out_dir=out_dir, device=device)
    backbone.requires_grad_(False).eval()
    return head.to(device).eval(), backbone, checkpoint
