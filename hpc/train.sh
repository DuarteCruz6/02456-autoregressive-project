#!/bin/sh
#BSUB -q gpuv100
#BSUB -J train
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 3:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/train.out
#BSUB -e hpc/logs/train.err

# Submit your training run to a GPU queue:   bsub < hpc/train.sh
#
# Five modes, one #BSUB header, each selected by which variable is set:
#   (nothing)                                   the five architectures + 256 samples each, sweep, ablation
#   SEED=<n>                                    seeded architecture study, runs named <model>_s<SEED>
#   BACKBONE=<run>                              the seven classifier heads on that frozen generator
#   GUIDED=1 BACKBONE=<run>                     the classifier-guidance lambda sweep (trains nothing)
#   FOLD=1 BACKBONE=<run> FAMILY=<f> SEED=<n>   SMFold one (family, seed) block of that sweep
#
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd "${LS_SUBCWD:-$(dirname "$0")/..}"   # bsub < runs a copy from ~/.lsbatch; LS_SUBCWD is where it was submitted
source hpc/env.sh   # uv on the PATH, caches off the home quota

# Everything Phase 1 needs: the architectures, a hyperparameter sweep, the MLP context ablation.
# Subsets:  bsub -env "all, MODELS=gru, BEST=gru" < hpc/train.sh
#
# The seven Phase 2 heads on one frozen generator instead:
#
#     bsub -env "all, BACKBONE=lstm_s0" -W 0:45 -J train_head \
#          -o hpc/logs/train_head.out -e hpc/logs/train_head.err < hpc/train.sh
#
BACKBONE="${BACKBONE:-}"
GUIDED="${GUIDED:-}"
FOLD="${FOLD:-}"
FAMILY="${FAMILY:-}"

if [ -n "$FOLD" ]; then
    if [ -n "$GUIDED" ]; then
        echo "FOLD and GUIDED are different modes: GUIDED generates the sweep, FOLD folds it" >&2
        exit 1
    fi
    if [ -z "$BACKBONE" ] || [ -z "$FAMILY" ] || [ -z "${SEED:-}" ]; then
        echo "FOLD mode needs BACKBONE, FAMILY and SEED, e.g." >&2
        echo "  bsub -env \"all, FOLD=1, BACKBONE=lstm_s0, FAMILY=HU, SEED=0\" -W 2:00 \\" >&2
        echo "       -J fold_HU_s0 < hpc/train.sh" >&2
        exit 1
    fi
    DRY_RUN="${DRY_RUN:-}"
    FOLD_SWEEP="${FOLD_SWEEP:-eval/fold_sweep.py}"
    PROBE="${PROBE:-1}"
    PROBE_NUM="${PROBE_NUM:-16}"
    CELL_NUM="${CELL_NUM:-256}"
    PENDING="${PENDING:-hpc/logs/fold_${FAMILY}_s${SEED}_pending.txt}"
    SAMPLES="results/sequences/${BACKBONE}_cg_${FAMILY}.csv"

    if [ ! -f "$SAMPLES" ]; then
        echo "$SAMPLES not found: generate the sweep first" >&2
        echo "  bsub -env \"all, BACKBONE=$BACKBONE, GUIDED=1\" -W 1:00 < hpc/train.sh" >&2
        exit 1
    fi

    # exit 3 = cut to one folded seed, exit 4 = escalate
    if [ "$PROBE" != 0 ]; then
        echo "== timing probe"
        ${DRY_RUN:+echo} uv run --group eval python "$FOLD_SWEEP" probe \
            --backbone "$BACKBONE" --num "$PROBE_NUM"
    else
        echo "== timing probe SKIPPED because PROBE=0 was set" >&2
    fi

    # one CSV per (lam, seed) cell, and the list of the ones not already sealed
    echo "== cells of $FAMILY seed $SEED"
    ${DRY_RUN:+echo} uv run python "$FOLD_SWEEP" shard \
        --backbone "$BACKBONE" --family "$FAMILY" --seed "$SEED" --pending-file "$PENDING"

    if [ -n "$DRY_RUN" ]; then
        echo "   (dry run: the pending list is normally read from $PENDING here)"
        PENDING_CELLS="$(uv run python "$FOLD_SWEEP" shard --backbone "$BACKBONE" \
            --family "$FAMILY" --seed "$SEED" 2>/dev/null \
            | awk '$NF == "pending" {print $1}')"
    else
        PENDING_CELLS="$(cat "$PENDING")"
    fi

    for CELL in $PENDING_CELLS; do
        OUT="results/eval/_shards/$CELL"
        echo "== folding $CELL ($CELL_NUM sequences) -> $OUT"
        ${DRY_RUN:+echo} uv run --group eval python eval/eval.py \
            --samples "$OUT/cell.csv" --out "$OUT" --fold
        # the seal reads the table back before trusting it
        ${DRY_RUN:+echo} uv run python "$FOLD_SWEEP" seal \
            --setting "$CELL" --expect "$CELL_NUM" --fold
    done

    # the family directory
    echo "== merging $FAMILY"
    ${DRY_RUN:+echo} uv run python "$FOLD_SWEEP" merge --backbone "$BACKBONE" --family "$FAMILY" --allow-partial

    echo "Done. results/eval/${BACKBONE}_cg_${FAMILY}/{eval.csv,summary.csv,pdb/}"
    echo "On a wall-clock kill, resubmit the identical line: sealed cells are skipped."
    echo "NEXT, by hand, once all 9 jobs (3 families x 3 seeds) have finished: uv run python $FOLD_SWEEP check-lam0 --backbone $BACKBONE"
    exit 0
fi

# FAMILY is meaningful only in fold mode
if [ -n "$FAMILY" ]; then
    echo "FAMILY is only used by FOLD mode; did you mean to set FOLD=1?" >&2
    echo "  (the guided sweep selects families with SWEEP_FAMILIES)" >&2
    exit 1
fi

if [ -n "$GUIDED" ]; then
    if [ -n "${SEED:-}" ]; then
        echo "GUIDED and SEED are different modes: unset SEED (the guided sampling seeds are SEEDS)" >&2
        exit 1
    fi
    if [ -z "$BACKBONE" ]; then
        echo "BACKBONE is required in guided mode, e.g." >&2
        echo "  bsub -env \"all, BACKBONE=lstm_s0, GUIDED=1\" < hpc/train.sh" >&2
        exit 1
    fi
    DRY_RUN="${DRY_RUN:-}"
    HEAD="${HEAD:-${BACKBONE}_head_linear_s0}"

    SWEEP_FAMILIES="${SWEEP_FAMILIES:-HU AcyP HPr}"
    LAMS="${LAMS:-0 0.5 1 2 5}"
    SEEDS="${SEEDS:-0 1 2}"
    NUM="${NUM:-256}"
    OUT_SUFFIX="${OUT_SUFFIX:-}"
    PROBE="${PROBE:-1}"
    PROBE_NUM="${PROBE_NUM:-16}"

    if [ ! -f "runs/$HEAD/head.pt" ]; then
        if [ -n "$DRY_RUN" ]; then
            echo "note: runs/$HEAD/head.pt is missing; continuing because DRY_RUN is set" >&2
        else
            echo "runs/$HEAD/head.pt not found: train the heads first" >&2
            echo "  bsub -env \"all, BACKBONE=$BACKBONE\" -W 0:45 -J train_head < hpc/train.sh" >&2
            exit 1
        fi
    fi

    FIRST_FAMILY="$(echo "$SWEEP_FAMILIES" | awk '{print $1}')"
    if [ "$PROBE" != 0 ]; then
        echo "== timing probe: $PROBE_NUM samples at lam=1 on $FIRST_FAMILY"
        ${DRY_RUN:+echo} uv run python generate_guided.py \
            --backbone "$BACKBONE" --head "$HEAD" --family "$FIRST_FAMILY" \
            --probe --num "$PROBE_NUM"
        echo "   (over 90 min extrapolated: stop here and investigate before the full sweep)"
    fi

    WRITTEN=""
    for FAMILY in $SWEEP_FAMILIES; do
        OUT="results/sequences/${BACKBONE}_cg_${FAMILY}${OUT_SUFFIX}.csv"
        if [ -f "$OUT" ]; then
            echo "== $FAMILY: $OUT already exists, skipping"
            WRITTEN="$WRITTEN $OUT"
            continue
        fi
        echo "== $FAMILY: lam {$LAMS} x seeds {$SEEDS} x $NUM -> $OUT"
        ${DRY_RUN:+echo} uv run python generate_guided.py \
            --backbone "$BACKBONE" --head "$HEAD" --family "$FAMILY" \
            --lam $LAMS --seeds $SEEDS --num "$NUM" --out "$OUT"
        WRITTEN="$WRITTEN $OUT"
    done

    echo "== lambda=0 cross-family identity check"
    ${DRY_RUN:+echo} uv run python generate_guided.py --check-lam0 $WRITTEN

    echo "Done. Sweep CSVs and _stats.csv sidecars in results/sequences/"
    echo "Next, on the LOGIN node (CPU, minutes, no GPU) -- 15 sets and a 15-row summary.csv each:"
    for OUT in $WRITTEN; do
        echo "uv run python eval/eval.py --samples $OUT"
    done
    exit 0
fi

if [ -n "$BACKBONE" ]; then
    if [ -n "${SEED:-}" ]; then
        echo "BACKBONE and SEED are different modes: unset one (head seeds are SEEDS/JUDGE_SEED)" >&2
        exit 1
    fi
    DRY_RUN="${DRY_RUN:-}"
    EPOCHS="${EPOCHS:-20}"
    SEEDS="${SEEDS:-0 1 2}"
    KINDS="${KINDS:-linear mlp}"     # linear first since it is the baseline
    JUDGE_KIND="${JUDGE_KIND:-mlp}"  # held-out head B, which is a different kind and a different seed from head A
    JUDGE_SEED="${JUDGE_SEED:-7}"

    if [ ! -f "runs/$BACKBONE/best.pt" ]; then
        if [ -n "$DRY_RUN" ]; then
            echo "note: runs/$BACKBONE/best.pt is missing; continuing because DRY_RUN is set" >&2
        else
            echo "runs/$BACKBONE/best.pt not found: train the generator first (hpc/train.sh)" >&2
            exit 1
        fi
    fi

    # one head run (kind, seed, run name)
    train_one() {
        KIND="$1"; HEAD_SEED="$2"; RUN="$3"
        if [ -f "runs/$RUN/.complete" ]; then
            echo "== $RUN: already complete, skipping"
            return 0
        fi
        echo "== training $RUN: $KIND head, seed $HEAD_SEED, on frozen $BACKBONE"
        ${DRY_RUN:+echo} uv run python train_head.py \
            --backbone "$BACKBONE" --kind "$KIND" --seed "$HEAD_SEED" \
            --epochs "$EPOCHS" --run-name "$RUN"
        [ -n "$DRY_RUN" ] || touch "runs/$RUN/.complete"
    }

    for KIND in $KINDS; do
        for HEAD_SEED in $SEEDS; do
            train_one "$KIND" "$HEAD_SEED" "${BACKBONE}_head_${KIND}_s${HEAD_SEED}"
        done
    done

    train_one "$JUDGE_KIND" "$JUDGE_SEED" "${BACKBONE}_head_judge_s${JUDGE_SEED}"

    echo "Done. Seven heads in runs/${BACKBONE}_head_*/{head.pt,history.csv}"
    echo "Next, on the LOGIN node (CPU, minutes, no GPU):"
    echo "uv run python train_head.py --composition-baseline"
    exit 0
fi

# if SEED is set, then section1 is a 3-seed study with one submission per seed
# if SEED is unset, then this runs the Phase1 script
SEED="${SEED:-}"
SFX="${SEED:+_s$SEED}"                # suffixes every seeded run name
SEED_ARG="${SEED:+--seed $SEED}"
if [ -n "$SEED" ]; then PHASE1=0; else PHASE1=1; fi

SWEEP="${SWEEP:-$PHASE1}"
ABLATION="${ABLATION:-$PHASE1}"
SAMPLE="${SAMPLE:-$PHASE1}"

# 1. the architectures, all at the same settings, and 256 samples from each
MODELS="${MODELS:-mlp rnn gru lstm transformer}"
for M in $MODELS; do
    RUN="$M$SFX"
    # resume on requeue
    if [ -n "$SEED" ] && [ -f "runs/$RUN/.complete" ]; then
        echo "== $RUN: already complete, skipping"
        continue
    fi
    echo "== training $RUN"
    uv run python train.py --model "$M" $SEED_ARG ${SEED:+--run-name "$RUN"}
    [ -z "$SEED" ] || touch "runs/$RUN/.complete"
    [ "$SAMPLE" = 0 ] || uv run python generate.py --run "$RUN" --num 256
done

# 2. sweep one model, one setting at a time. Not sampled: these are for the validation table.
if [ "$SWEEP" != 0 ]; then
    BEST="${BEST:-gru}"
    echo "== sweep on $BEST"
    uv run python train.py --model "$BEST" $SEED_ARG --lr 3e-4        --run-name "${BEST}_lr3e-4$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --lr 3e-3        --run-name "${BEST}_lr3e-3$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --hidden-dim 128 --run-name "${BEST}_h128$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --hidden-dim 512 --run-name "${BEST}_h512$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --dropout 0.3    --run-name "${BEST}_do0.3$SFX"
    uv run python train.py --model "$BEST" $SEED_ARG --num-layers 3   --run-name "${BEST}_L3$SFX"
fi

# 3. what a wider fixed window buys the MLP
if [ "$ABLATION" != 0 ]; then
    for C in 5 10 20; do
        echo "== mlp context $C"
        uv run python train.py --model mlp $SEED_ARG --context "$C" --run-name "mlp_ctx$C$SFX"
    done
fi

echo "Done. Results in runs/<name>/, samples in results/sequences/"
