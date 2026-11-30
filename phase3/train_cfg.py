# Train conditional models with labeled dropout for classifier-free guidance (CFG).
# Trains with family labels; randomly drops class embedding so the model learns both 
# conditional and unconditional generation. Saves to runs_conditional/<run_name>/.


import argparse
import math
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from protgen.data import IGNORE_INDEX, ProteinDataset
from protgen.models import build_model
from protgen.data.first_token import FirstTokenDataset, condition_prefix

DEFAULTS = dict(epochs=30, batch_size=64, lr=1e-3, dropout=0.1, hidden_dim=256,
                num_layers=2, num_heads=4, label_dropout=0.15, seed=0)


def model_kwargs(name, *, hidden_dim, num_layers, dropout, num_heads, label_dropout, **ignored):
    # Translate hyperparameters into each conditional model's constructor arguments.
    if name == "first_token_lstm":
        return dict(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if name == "conditional_transformer":
        return dict(d_model=hidden_dim, num_heads=num_heads, num_layers=num_layers, 
                   dropout=dropout, label_dropout=label_dropout)
    # conditional RNN variants
    return dict(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout, 
               label_dropout=label_dropout)


def run_epoch(model, loader, device, optimizer=None, *, first_token=None, label_dropout=0.0):
    # One epoch: train if optimizer given, else validate. Returns mean NLL per token.
    training = optimizer is not None
    model.train(training)
    total_nll, total_tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, target, y, _ in loader:
            x, target, y = x.to(device), target.to(device), y.to(device)
            
            if first_token is None:
                logits = model(x, y=y)
            else:
                x = condition_prefix(x, y, first_token["family_token_ids"],
                                     first_token["null_token_id"],
                                     label_dropout if training else 0.0)
                logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(),
                                   ignore_index=IGNORE_INDEX, reduction="sum")
            n_tokens = int((target != IGNORE_INDEX).sum())
            
            if training:
                optimizer.zero_grad()
                (loss / n_tokens).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            total_nll += loss.item()
            total_tokens += n_tokens
    
    return total_nll / total_tokens


def load_model(run_name, out_dir="runs_conditional", device=None):
    # Rebuild a conditional run's best checkpoint.
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(out_dir) / run_name / "best.pt", map_location=device)
    model = build_model(checkpoint["model"], checkpoint["vocab_size"], **checkpoint["kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def load_splits(data_dir="data", *, first_token=False):
    # (train, val) datasets.
    data_dir = Path(data_dir)
    dataset = FirstTokenDataset if first_token else ProteinDataset
    return dataset(data_dir / "train.csv"), dataset(data_dir / "val.csv")


def train_model(name, *, splits=None, run_name=None, out_dir="runs_conditional", device=None, 
                log=print, **hp):

    config = {**DEFAULTS, **hp}
    unknown = set(hp) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown hyperparameter(s): {sorted(unknown)}")
    if config["epochs"] < 1:
        raise ValueError("epochs must be at least 1")
    if not 0.0 <= config["label_dropout"] <= 1.0:
        raise ValueError("label_dropout must be between 0 and 1")
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    
    if splits is None:
        train_data, val_data = load_splits(first_token=name == "first_token_lstm")
    else:
        train_data, val_data = splits
    
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_data, batch_size=config["batch_size"])
    
    run_name = run_name or name
    run_dir = Path(out_dir) / run_name
    if name == "first_token_lstm" and (run_dir / "best.pt").exists():
        raise FileExistsError(f"checkpoint already exists: {run_dir / 'best.pt'}")
    run_dir.mkdir(parents=True, exist_ok=True)
    
    first_token = None
    if name == "first_token_lstm":
        if not isinstance(train_data, FirstTokenDataset) or not isinstance(val_data, FirstTokenDataset):
            raise ValueError("first_token_lstm requires FirstTokenDataset for training and validation")
        first_token = dict(family_token_ids=train_data.family_token_ids,
                           null_token_id=train_data.null_token_id)
        if (train_data.vocab_size != val_data.vocab_size
                or first_token["family_token_ids"] != val_data.family_token_ids
                or first_token["null_token_id"] != val_data.null_token_id):
            raise ValueError("training and validation token mappings must match")

    model = build_model(name, train_data.vocab_size, **model_kwargs(name, **config))
    model = model.to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{name:20} {n_params:10,} params")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    history = []
    best_val_nll = float("inf")
    best_state = None
    
    for epoch in range(1, config["epochs"] + 1):
        if first_token is None:
            train_nll = run_epoch(model, train_loader, device, optimizer)
            val_nll = run_epoch(model, val_loader, device)
        else:
            train_nll = run_epoch(model, train_loader, device, optimizer,
                                  first_token=first_token, label_dropout=config["label_dropout"])
            val_nll = run_epoch(model, val_loader, device, first_token=first_token)
        if not math.isfinite(val_nll):
            raise RuntimeError(f"Non-finite validation NLL at epoch {epoch}: {val_nll}")
        ppl = math.exp(val_nll)
        
        history.append(dict(epoch=epoch, train_nll=train_nll, train_ppl=math.exp(train_nll),
                           val_nll=val_nll, val_ppl=ppl))
        
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
        
        if epoch % 5 == 0 or epoch == 1:
            log(f"  epoch {epoch:3}  train {math.exp(train_nll):6.2f}  val {ppl:6.2f}")
    
    # Save best checkpoint
    if best_state is None:
        raise RuntimeError("Training produced no valid validation checkpoint")
    model.load_state_dict(best_state)
    checkpoint = {
        "model": name,
        "vocab_size": train_data.vocab_size,
        "kwargs": model_kwargs(name, **config),
        "config": config,
        "state_dict": best_state,
        "val_nll": best_val_nll,
        "epoch": best_epoch,
    }
    if first_token is not None:
        checkpoint["first_token"] = first_token
    torch.save(checkpoint, run_dir / "best.pt")
    
    # Save history
    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "history.csv", index=False)
    
    log(f"  best     epoch {best_epoch:3}  val {math.exp(best_val_nll):6.2f}")
    log(f"  saved to {run_dir / 'best.pt'}")
    
    return {
        "run": run_name,
        "model": name,
        "params": n_params,
        "best_val_nll": best_val_nll,
        "best_val_ppl": math.exp(best_val_nll),
        "best_epoch": best_epoch,
        "history": history_df,
        **config,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, 
                  choices=["first_token_lstm", "conditional_mlp", "conditional_rnn", "conditional_gru",
                          "conditional_lstm", "conditional_transformer"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--label-dropout", type=float, default=DEFAULTS["label_dropout"])
    p.add_argument("--hidden-dim", type=int, default=DEFAULTS["hidden_dim"],
                  help="RNN hidden size, or the transformer's d_model")
    p.add_argument("--num-layers", type=int, default=DEFAULTS["num_layers"])
    p.add_argument("--num-heads", type=int, default=DEFAULTS["num_heads"], help="transformer only")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--run-name", default=None, help="output folder (default: the model name)")
    args = vars(p.parse_args())
    
    name, run_name = args.pop("model"), args.pop("run_name")
    train_model(name, run_name=run_name, **args)
