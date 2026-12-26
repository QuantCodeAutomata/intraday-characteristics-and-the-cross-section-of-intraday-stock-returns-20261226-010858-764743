#!/usr/bin/env bash
# Runs the tests and every experiment; pass --full for the paper's configuration.
set -uo pipefail
cd "$(dirname "$0")"

python -m pytest || exit 1
python -m data.data_loader "$@" || exit 1
for experiment in exp1 exp2 exp3 exp4 exp5 exp6; do
    python -m "exp.${experiment}" "$@" || exit 1
done
for check in training_rows forest_leaf calendar_variables days_per_month universe_size; do
    python -m "exp.${check}" || exit 1
done
