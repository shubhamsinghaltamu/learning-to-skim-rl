#!/usr/bin/env bash
# Reproduces every experiment in the report (2 seeds). CPU only; about 1.5 hours on 2 cores.
# Usage: bash scripts/run_all.sh [NUM_PARALLEL_JOBS]
set -euo pipefail
cd "$(dirname "$0")/.."
P=${1:-2}
SEEDS="0 1"
mkdir -p logs runs

# Stage 1: supervised readers (full-reading reference and first-N-words baselines)
{
  for s in $SEEDS; do
    echo "python3 -m skimrl.train_supervised --seed $s > logs/full_s$s.log 2>&1"
  done
} | xargs -P "$P" -I{} bash -c "{}"

# Stage 2: first-N-words baselines (fine-tuned from the full reader) and RL skimming agents (all start from runs/full_s<seed>/reader.pt)
{
  for s in $SEEDS; do
    for n in 50 100 200; do
      echo "python3 -m skimrl.train_supervised --seed $s --prefix $n --epochs 1 --lr 3e-4 --init runs/full_s$s/reader.pt > logs/prefix${n}_s$s.log 2>&1"
    done
    echo "python3 -m skimrl.train_rl --seed $s --algo ppo --lam cond --epochs 1.5 > logs/ppo_cond_s$s.log 2>&1"
    echo "python3 -m skimrl.train_rl --seed $s --algo ppo --lam cond --epochs 4.5 --name ppo_cond_long > logs/ppo_cond_long_s$s.log 2>&1"
    echo "python3 -m skimrl.train_rl --seed $s --algo reinforce --lam cond --epochs 1.5 > logs/reinforce_cond_s$s.log 2>&1"
    echo "python3 -m skimrl.train_rl --seed $s --algo reinforce --lam 0 --max_jumps 10 --epochs 1.5 > logs/lstmjump_s$s.log 2>&1"
    for l in 0 0.1 0.25 0.5 1.0; do
      echo "python3 -m skimrl.train_rl --seed $s --algo ppo --lam $l --epochs 1.5 > logs/ppo_lam${l}_s$s.log 2>&1"
    done
  done
} | xargs -P "$P" -I{} bash -c "{}"

# Stage 3: tables, statistics and figures
python3 -m skimrl.analyze
