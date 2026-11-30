# Phase 3: classifier-free guidance

The existing `phase3_gru_better` checkpoint and its AcyP results are the separate-embedding
GRU experiment. Keep those files: the first-token LSTM below is a new experiment.

The new LSTM uses the existing 23 residue/special-token IDs plus three family tokens and
`<UNC>`. During training, the family token replaces `<BOS>`; label dropout replaces it
with `<UNC>`. Validation is conditional. At sampling time all four new tokens are masked
from generated residues. The Phase 2 LSTM and its vocabulary are unchanged.

## 1. Train on HPC

From the project directory, after obtaining the updated code on HPC:

```bash
bsub -q gpuv100 -n 4 -gpu "num=1:mode=exclusive_process" -R "rusage[mem=8GB]" -W 3:00 -J cfg_lstm_train -o hpc/logs/cfg_lstm_train.out -e hpc/logs/cfg_lstm_train.err "uv run python phase3/train_cfg.py --model first_token_lstm --run-name phase3_lstm_first_token --epochs 30 --label-dropout 0.15 --seed 0"
```

Check `bjobs` and the job logs. On successful completion the checkpoint and history are
in `runs_conditional/phase3_lstm_first_token/`. The command refuses to overwrite an existing
checkpoint of that name. Inspect the validation history before proceeding; if the best
epoch is the final one, report that training may not have converged.

## 2. Generate and fold AcyP

Only after training succeeds:

```bash
bsub -q gpuv100 -n 4 -gpu "num=1:mode=exclusive_process" -R "rusage[mem=8GB]" -W 3:00 -J cfg_lstm_sample -o hpc/logs/cfg_lstm_sample.out -e hpc/logs/cfg_lstm_sample.err "uv run python phase3/generate_cfg.py --run phase3_lstm_first_token --family 0 --scales 0 1 2 3 --seeds 0 1 2 --num 100"
```

After that job finishes, check the CSV contains 1,200 unique IDs, with 100 sequences per
scale and seed. Then fold them:

```bash
bsub -q gpuv100 -n 4 -gpu "num=1:mode=exclusive_process" -R "rusage[mem=8GB]" -W 3:00 -J cfg_lstm_fold -o hpc/logs/cfg_lstm_fold.out -e hpc/logs/cfg_lstm_fold.err "uv run --group eval python eval/eval.py --samples results/sequences/phase3_lstm_first_token_cfg_AcyP.csv --fold"
```

Check the fold job succeeded and all 1,200 rows in
`results/eval/phase3_lstm_first_token_cfg_AcyP/eval.csv` have pLDDT. Do not rerun
`eval/eval.py` without `--fold` on that same output: it replaces the folded table.
This direct fold job is not the Phase 2 `fold_sweep.py` sharding pipeline.

`guidance` is the code's scale: 0 is unconditional, 1 is ordinary conditioning, and 2 or
3 boosts conditioning. The CSV's `w` is the PDF's notation, `guidance - 1`; therefore the
unconditional point has `w=-1` and ordinary conditioning has `w=0`.

## 3. Use the same Phase 2 judge

Obtain `runs/lstm_s0/best.pt` and `runs/lstm_s0_head_judge_s7/head.pt` from the Phase 2
owner if they are not in your HPC checkout. They are ignored by Git. The head checkpoint
identifies its own backbone; both files must be from the Phase 2 run.

```bash
uv run python eval/score_cfg_judge.py --samples results/sequences/phase3_lstm_first_token_cfg_AcyP.csv --eval results/eval/phase3_lstm_first_token_cfg_AcyP/eval.csv --out results/guidance/phase3_lstm_first_token_AcyP
```

The script checks sample IDs and sequences against the folded table, requires complete
pLDDT, and writes per-sequence scores, per-seed cells, and a per-scale summary. It refuses
to overwrite existing judge tables. To score the existing GRU experiment too, use its
sample and folded CSVs with a different `--out`.

For the combined plot in `notebooks/phase3_classifier_free_guidance.ipynb`, also obtain the
Phase 2 `results/guidance/judge_by_lambda.csv` from the Phase 2 owner, or regenerate it
using their guidance notebook and input artifacts. The notebook keeps the old GRU analysis
and shows a missing-file message until both LSTM comparison tables are present.

The Phase 2 sweep used 256 samples per seed and setting; this plan uses 100. Both use three
sampling seeds for a single trained model, not three independently trained models. A judge
score is not ground truth and pLDDT is structural confidence, not proof of function.
