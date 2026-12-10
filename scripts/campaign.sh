#!/usr/bin/env bash
# Chiến dịch thực nghiệm chính (13 thuật toán, giao thức đầy đủ, 30 lần chạy).
# Chạy lại an toàn: runner bỏ qua các lần chạy đã có kết quả.
cd "$(dirname "$0")/.." || exit 1
# Nhật ký: bash scripts/campaign.sh > logs/campaign.log 2>&1
PY=./.venv/Scripts/python.exe
ALGOS="qpso pso ga de clpso dms_pso gwo lshade cmaes aqpso gqpso dm_qpso ed_qpso"
JOBS=${JOBS:-4}
$PY -m evobench.runner --algo $ALGOS --suite cec2017 --dims 10 --jobs $JOBS
$PY -m evobench.runner --algo $ALGOS --suite cec2022 --dims 10 --jobs $JOBS
$PY -m evobench.runner --algo $ALGOS --suite cec2022 --dims 20 --jobs $JOBS
$PY -m evobench.runner --algo $ALGOS --suite cec2017 --dims 30 --jobs $JOBS
$PY -m evobench.runner --algo $ALGOS --suite cec2017 --dims 50 --jobs $JOBS
$PY -m evobench.runner --algo $ALGOS --suite cec2017 --dims 100 --jobs $JOBS
