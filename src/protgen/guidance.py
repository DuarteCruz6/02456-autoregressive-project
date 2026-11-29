"""
classifier-guided sampling

    log p~(x_i | x_<i, y*) = log p_theta(x_i | x_<i) + lam * log p_phi(y* | x_<=i)
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from protgen.data import AA
from protgen.models.mlp import FIRST_RESIDUE
from protgen.sampling import BOS, EOS, PAD, decode, sample
from protgen.training import resolve_device

NUM_RESIDUES = len(AA) # 20 candidate tokens per position

# token the sample can actually choose (20 residues + <EOS>)
LEGAL_TOKENS = sorted({*range(FIRST_RESIDUE, FIRST_RESIDUE + NUM_RESIDUES), EOS})


def _state_repeat(state: Tensor | tuple[Tensor, ...] | None,
                  repeats: int) -> Tensor | tuple[Tensor, ...] | None:
    # widens a recurrent state along its batch dim; from (L, B, H) to (L, B*repeats, H)
    
    # dim = 1 is the btach dimension; repeat_interleave lays the result
    # out as [b0 x repeats, b1 x repeats, ...]
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(t.repeat_interleave(repeats, dim=1) for t in state)
    return state.repeat_interleave(repeats, dim=1)


@torch.no_grad()
def guidance_logprobs(backbone: nn.Module, head: nn.Module, h_prev: Tensor,
                      state: Tensor | tuple[Tensor, ...] | None, y_star: int, *,
                      vocab_size: int) -> Tensor:
    # log p_phi(y = y* | x_<i, x_i = v) for every token v, as (B, vocab_size)
    batch = h_prev.size(0) # h_prev is the top-layer output after consuming the prefix
    num_classes = getattr(head, "num_classes", None)
    if num_classes is not None and not 0 <= y_star < num_classes:
        raise ValueError(f"y_star must be in [0, {num_classes}), got {y_star}")

    # one batched cell step instead of 20 sequence re-encodings
    candidates = torch.arange(FIRST_RESIDUE, FIRST_RESIDUE + NUM_RESIDUES, device=h_prev.device) # (20,) residue ids
    x_cand = candidates.repeat(batch)
    state_rep = _state_repeat(state, NUM_RESIDUES)
    _, h_cand, _ = backbone.step(x_cand, state_rep)
    logits_cand = head(h_cand).view(batch, NUM_RESIDUES, -1)
    # log_softmax exactly once per factor
    guide_aa = F.log_softmax(logits_cand, dim=-1)[:, :, y_star]
    guide_eos = F.log_softmax(head(h_prev), dim=-1)[:, y_star]
    
    # zeros(B, vocab_size) read from the generator
    guide = h_prev.new_zeros((batch, vocab_size))
    guide[:, FIRST_RESIDUE:FIRST_RESIDUE + NUM_RESIDUES] = guide_aa
    guide[:, EOS] = guide_eos
    return guide


def residue_lengths(tokens: Tensor) -> tuple[Tensor, Tensor]:
    # (lengths, has_eos) for sampled rows
    # since L is the first <EOS> index minus one, then a row whose first <EOS> sits at idx j
    # carries residues at 1 ... j-1
    is_eos = tokens == EOS
    has_eos = is_eos.any(dim=1)
    first_eos = is_eos.int().argmax(dim=1)
    width = tokens.size(1)
    lengths = torch.where(has_eos, first_eos - 1, torch.full_like(first_eos, width - 1))
    return lengths, has_eos


@torch.no_grad()
def target_logprob(backbone: nn.Module, head: nn.Module, tokens: Tensor, y_star: int) -> Tensor:
    # log p_phi(y* | x_1:L) on completed rows, at the last residue position of each

    lengths, _ = residue_lengths(tokens)
    lengths = lengths.clamp(min=1) # step 0 masks <EOS>, so L >= 1

    h = backbone.features(tokens)
    index = lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
    h_at_l = h.gather(1, index).squeeze(1)
    return F.log_softmax(head(h_at_l), dim=-1)[:, y_star]


class _GuidanceHook:
    def __init__(self, backbone: nn.Module, head: nn.Module, y_star: int, lam: float) -> None:
        self.backbone = backbone
        self.head = head
        self.y_star = y_star
        self.lam = lam
        self.state: Tensor | tuple[Tensor, ...] | None = None
        self.h_prev: Tensor | None = None
        self.consumed = 0
        self.shift_sum = 0.0
        self.positions = 0

    def _absorb(self, prefix: Tensor) -> None:
        # advance the carried state over the columns of prefix that are not yet consumed
        while self.consumed < prefix.size(1):
            with torch.no_grad():
                _, self.h_prev, self.state = self.backbone.step(prefix[:, self.consumed], self.state)
            self.consumed += 1

    def __call__(self, logits: Tensor, prefix: Tensor, step: int) -> Tensor:
        self._absorb(prefix)
        guide = guidance_logprobs(self.backbone, self.head, self.h_prev, self.state, self.y_star, vocab_size=logits.size(-1))
        legal = guide[:, LEGAL_TOKENS]
        shift = self.lam * (legal.max(dim=-1).values - legal.mean(dim=-1))
        self.shift_sum += float(shift.mean())
        self.positions += 1
        return logits + self.lam * guide
    
    
def _greedy_guided(backbone: nn.Module, head: nn.Module, num_samples: int, y_star: int, *,
                   lam: float, max_len: int, device: torch.device,
                   bos_token: int) -> tuple[list[str], Tensor, _GuidanceHook]:
    hook = _GuidanceHook(backbone, head, y_star, lam)
    masked = sorted({PAD, BOS, bos_token})
    x = torch.full((num_samples, 1), bos_token, dtype=torch.long, device=device)
    done = torch.zeros(num_samples, dtype=torch.bool, device=device)
    for step in range(max_len - 1):
        with torch.no_grad():
            logits = backbone(x)[:, -1]
        score = hook(logits, x, step)
        score[:, masked] = float("-inf")
        if step == 0:
            score[:, EOS] = float("-inf")
        nxt = score.argmax(dim=-1, keepdim=True)
        nxt[done] = EOS
        x = torch.cat([x, nxt], dim=1)
        done |= nxt.squeeze(1) == EOS
        if done.all():
            break
    return [decode(row[1:]) for row in x.cpu()], x, hook


def guided_sample(backbone: nn.Module, head: nn.Module, num_samples: int, y_star: int, *,
                  lam: float = 1.0, max_len: int = 129, temperature: float = 1.0,
                  device: str | torch.device | None = None, bos_token: int = BOS,
                  return_tokens: bool = False, return_stats: bool = False):
    # sample num_samples sequences from the family-guided distribution, as residue strings
    
    if not hasattr(backbone, "step"):
        raise TypeError(f"guided_sample needs a recurrent backbone with .step();{type(backbone).__name__} has none")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    device = resolve_device(device)
    backbone = backbone.to(device)
    head = head.to(device)

    was_training_backbone, was_training_head = backbone.training, head.training
    backbone.eval()
    head.eval()
    try:
        if temperature == 0.0:
            seqs, tokens, hook = _greedy_guided(backbone, head, num_samples, y_star, lam=lam,
                                                max_len=max_len, device=device,
                                                bos_token=bos_token)
        else:
            hook = _GuidanceHook(backbone, head, y_star, lam)
            seqs, tokens = sample(backbone, num_samples, max_len=max_len,
                                  temperature=temperature, device=device,
                                  logits_fn=hook, return_tokens=True,
                                  start_token=bos_token)
        logp_final = target_logprob(backbone, head, tokens, y_star)
        lengths, has_eos = residue_lengths(tokens)
        stats = dict(
            lam=lam, y_star=y_star, temperature=temperature, num_samples=num_samples,
            num_positions=hook.positions,
            mean_guidance_shift=hook.shift_sum / max(hook.positions, 1),
            mean_logp_target_final=float(logp_final.mean()),
            mean_p_target_final=float(logp_final.exp().mean()),
            mean_length=float(lengths.float().mean()),
            truncated_rate=float((~has_eos).float().mean()),
        )
    finally:
        backbone.train(was_training_backbone)
        head.train(was_training_head)

    out: tuple = (seqs,)
    if return_tokens:
        out += (tokens,)
    if return_stats:
        out += (stats,)
    return out[0] if len(out) == 1 else out


__all__ = ["LEGAL_TOKENS", "NUM_RESIDUES", "guidance_logprobs", "guided_sample",
           "residue_lengths", "target_logprob"]
