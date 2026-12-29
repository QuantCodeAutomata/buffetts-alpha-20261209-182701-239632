#!/usr/bin/env bash
# Runs the test suite and every experiment; results are written to results/.
set -eu
PYTHON="${PYTHON:-$(command -v python || command -v python3)}"
"$PYTHON" -m pytest -q
"$PYTHON" -m exp.exp1_track_record
"$PYTHON" -m exp.exp2_leverage
"$PYTHON" -m exp.exp3_float_cost
"$PYTHON" -m exp.exp4_decomposition
"$PYTHON" -m exp.exp5_factor_regressions
"$PYTHON" -m exp.exp6_style_in_sample
"$PYTHON" -m exp.exp7_style_out_of_sample
