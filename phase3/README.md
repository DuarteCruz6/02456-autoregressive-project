# Phase 3: Classifier-Free Guidance (CFG)

Conditional models with labeled dropout for class-guided protein generation.

## Training

```bash
uv run python phase3/train_cfg.py --model conditional_gru
uv run python phase3/train_cfg.py --model conditional_transformer --epochs 40 --label-dropout 0.2
```

## Generation with Guidance

```bash
uv run python phase3/generate_cfg.py --run conditional_gru --guidance 1.0
uv run python phase3/generate_cfg.py --run conditional_gru --family 0 --guidance 1.5
```

## Models

- `conditional_rnn.py` - RNN/GRU/LSTM with class embedding
- `conditional_transformer.py` - Transformer with class embedding
- `train_cfg.py` - Training harness (CFG variant)
- `generate_cfg.py` - Sampling with guidance scale (CFG formula)

