#!/bin/bash
# after_done.slurm
# Anna Preto
# AstroDeep Project
# Watcher (2026-11-29): submits a job once every listed deblending run has finished (<deblend>/runs/<run>/DONE),
# whatever the number of resubmissions it took (a Slurm afterok dependency would fire after the first 2 h job of a
# chain). Each check is a 1-core job of a few seconds; while a run is not finished it submits itself again to start
# AFTER_DONE_EVERY minutes later (--begin). It gives up, without submitting anything, when a run has no DONE and no
# job of the given names is left in the queue (a failed training), or after AFTER_DONE_MAX checks.
# Environment (exported at submission, passed on with --export=ALL):
#   AFTER_DONE_RUNS     run names, space separated (e.g. "dbl3_k1 dbl3_c1")
#   AFTER_DONE_JOBS     Slurm job names of their trainings, comma separated (e.g. "dbl3_k1,dbl3_c1")
#   AFTER_DONE_SUBMIT   the sbatch command line to run once they are all finished (one string)
#   AFTER_DONE_EVERY    minutes between checks (default 20); AFTER_DONE_MAX checks at most (default 72)
#   DP2_ML_ROOT         as for the trainings
# Usage:
#   sbatch --account=fqn@cpu --partition=prepost --ntasks=1 --cpus-per-task=1 --time=00:05:00 \
#          --job-name=after_done --output=logs/after_done_%j.out --export=ALL scripts/jeanzay/ml/after_done.slurm
#SBATCH --job-name=after_done
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=logs/after_done_%j.out

set -uo pipefail
: "${AFTER_DONE_RUNS:?}" "${AFTER_DONE_JOBS:?}" "${AFTER_DONE_SUBMIT:?}" "${DP2_ML_ROOT:?}"
n="${AFTER_DONE_N:-1}"
every="${AFTER_DONE_EVERY:-20}"
runs_dir="$DP2_ML_ROOT/deblend/runs"
missing=()
for r in $AFTER_DONE_RUNS; do
    [[ -f "$runs_dir/$r/DONE" ]] || missing+=("$r")
done
echo "[after_done] check $n at $(date '+%F %T'): not finished: ${missing[*]:-none}"
if (( ${#missing[@]} == 0 )); then
    echo "[after_done] every run finished: $AFTER_DONE_SUBMIT"
    eval "$AFTER_DONE_SUBMIT"
    exit $?
fi
queued="$(squeue -h -u "$USER" -n "$AFTER_DONE_JOBS" -o '%i %j %T' 2>/dev/null)"
if [[ -z "$queued" ]]; then
    echo "[after_done] no job named $AFTER_DONE_JOBS in the queue and ${missing[*]} without DONE: giving up" >&2
    exit 1
fi
echo "$queued" | sed 's/^/[after_done]   /'
if (( n >= ${AFTER_DONE_MAX:-72} )); then
    echo "[after_done] $n checks: giving up" >&2
    exit 1
fi
sbatch --account="${SLURM_JOB_ACCOUNT:-fqn@cpu}" --partition="${SLURM_JOB_PARTITION:-prepost}" --ntasks=1 \
    --cpus-per-task=1 --time=00:05:00 --job-name=after_done --output="${SLURM_SUBMIT_DIR:-.}/logs/after_done_%j.out" \
    --begin="now+${every}minutes" --export=ALL,AFTER_DONE_N=$(( n + 1 )) \
    "${SLURM_SUBMIT_DIR:-.}/scripts/jeanzay/ml/after_done.slurm"
