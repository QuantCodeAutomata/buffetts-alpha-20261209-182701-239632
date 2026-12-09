#!/usr/bin/env bash
# Runs the test suite and every experiment; results are written to results/.
set -u
python -m pytest -q
python -m exp.exp1_track_record
python -m exp.exp2_leverage
python -m exp.exp3_float_cost
python -m exp.exp4_decomposition
python -m exp.exp5_factor_regressions
python -m exp.exp6_style_in_sample
python -m exp.exp7_style_out_of_sample
