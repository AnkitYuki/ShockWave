#!/bin/bash

# ==========================================================
# ShockWave Performance Test Launcher
# ==========================================================

# -----------------------------
# Editable Parameters
# -----------------------------

RUNS=1
MAX_CONCURRENCY=1024
TASK_TYPE=LanguageTranslation
PREFIX=vllm-xeon6-p
MOCK_RUN=yes
CONFIG_FILE=shockWave.conf

# -----------------------------
# Execution
# -----------------------------

python3 shockWavePerf.py \
  --runs=${RUNS} \
  --prefix=${PREFIX} \
  --max_concurrency=${MAX_CONCURRENCY} \
  --taskType=${TASK_TYPE} \
  --mock_run=${MOCK_RUN} \
  --config=${CONFIG_FILE}
