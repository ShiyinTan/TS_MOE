#!/bin/bash
set -euo pipefail
cd /home/shiyintan/Code/TS_MOE
export CUDA_VISIBLE_DEVICES=3
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tsmoe
exec python scripts/bench_bandung_full_test_speed.py --device cuda:0 2>&1 | tee results/bandung/full_test_speed_benchmark.log