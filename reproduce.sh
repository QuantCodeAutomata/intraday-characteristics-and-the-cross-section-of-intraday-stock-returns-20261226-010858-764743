#!/usr/bin/env bash
# Runs the tests and every experiment; pass --full for the paper's configuration.
set -uo pipefail
cd "$(dirname "$0")"

python -m pytest || exit 1
python -m data.data_loader "$@" || exit 1
for experiment in exp1 exp2 exp3 exp4 exp5 exp6; do
    python -m "exp.${experiment}" "$@" || exit 1
done
python -m exp.training_rows || exit 1
python -m exp.forest_leaf || exit 1
python -m exp.universe_size || exit 1
