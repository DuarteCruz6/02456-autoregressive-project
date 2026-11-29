#!/bin/sh
#BSUB -q gpuv100
#BSUB -J eval
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/eval.out
#BSUB -e hpc/logs/eval.err

# Score sample sets on a GPU, structures included:   bsub < hpc/eval.sh
#
# Run `bash hpc/setup_env.sh` once before this, to install the environment and download the
# ESMFold weights. Add your own sample CSVs to the list below; a name with no CSV is skipped with
# a message rather than failing the job, so this can be submitted before every model has been
# sampled. Each set lands in results/eval/<name>/.
#
# Uncomment the #BSUB -u/-B/-N lines to be emailed when the job starts and ends.
##BSUB -u <EMAIL_ADDRESS>
##BSUB -B
##BSUB -N

set -eu
cd "${LS_SUBCWD:-$(dirname "$0")/..}"   # bsub < runs a copy from ~/.lsbatch; LS_SUBCWD is where it was submitted
source hpc/env.sh

DRY_RUN="${DRY_RUN:-}"
BIG_SET="${BIG_SET:-1792}"
ALLOW_BIG="${ALLOW_BIG:-}"

SETS="${SETS:-control_real control_shuffled control_real_AcyP control_real_HPr control_real_HU \
mlp rnn gru lstm transformer \
lstm_s0_cg_HU lstm_s0_cg_AcyP lstm_s0_cg_HPr}"

# Names that must already have a CSV. These are ours and T10 produced them, so their absence is a
# typo or a missing generation step, not a set awaiting sampling.
REQUIRED_SETS="${REQUIRED_SETS:-lstm_s0_cg_HU lstm_s0_cg_AcyP lstm_s0_cg_HPr}"

MISSING=""
for NAME in $REQUIRED_SETS; do
    for LISTED in $SETS; do
        [ "$NAME" = "$LISTED" ] || continue
        if [ -f "results/sequences/$NAME.csv" ]; then
            echo "   required set $NAME -> results/sequences/$NAME.csv"
        else
            echo "   required set $NAME -> results/sequences/$NAME.csv MISSING" >&2
            MISSING="$MISSING $NAME"
        fi
    done
done
if [ -n "$MISSING" ]; then
    echo "" >&2
    echo "required sets with no CSV:$MISSING" >&2
    echo "Generate them first (hpc/train.sh GUIDED mode), or drop them from SETS/REQUIRED_SETS." >&2
    echo "Not continuing: a missing name here is skipped silently by the loop below, which is a" >&2
    echo "convenient way to fold nothing and report success." >&2
    exit 1
fi

# the controls, so this job needs nothing prepared by hand. Same --num as generate.py uses.
${DRY_RUN:+echo} uv run python eval/make_controls.py --num 256

# real test proteins of one family (256 each)
for FAMILY in AcyP HPr HU; do
    ${DRY_RUN:+echo} uv run python eval/make_family_control.py --family "$FAMILY" --num 256
done

for NAME in $SETS; do
    SAMPLES="results/sequences/$NAME.csv"
    if [ ! -f "$SAMPLES" ]; then
        echo "== $NAME: no $SAMPLES, skipping"
        continue
    fi
    ROWS=$(($(wc -l < "$SAMPLES") - 1))
    if [ "$ROWS" -gt "$BIG_SET" ] && [ -z "$ALLOW_BIG" ]; then
        echo "== $NAME: $ROWS rows, over BIG_SET=$BIG_SET, NOT folding here"
        echo "   Fold it in resumable per-(family, seed) blocks instead, nine submissions of:"
        echo "     bsub -env \"all, FOLD=1, BACKBONE=lstm_s0, FAMILY=<f>, SEED=<n>\" -W 2:00 \\"
        echo "          -J fold_<f>_s<n> < hpc/train.sh"
        echo "   Set ALLOW_BIG=1 to fold it here anyway, with a walltime to match."
        continue
    fi
    echo "== $NAME"
    ${DRY_RUN:+echo} bash hpc/run_eval.sh "$SAMPLES"
done

echo "Done. Each set is in results/eval/<name>/"
