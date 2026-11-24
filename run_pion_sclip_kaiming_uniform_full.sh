#!/usr/bin/env bash
# Pion + 谱裁剪 全量：kaiming_uniform，α=0.1，every=100000，set1-5 × seed1-3 = 15 run。
# 谱更新沿用 lr 共用（每 every 步 W←W−lr·G 再 clip）。16 并行 × 2 线程，断点续跑。无 wandb。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

INIT="kaiming_uniform"
ALPHA="0.1"
EVERY="100000"
LR="0.003"
SEQS=(1 2 3 4 5)
SEEDS=(1 2 3)
SAVE="results/pion_sclip_kaiming_uniform_full"
mkdir -p "$SAVE/logs"

total=0
count=0
for seq in "${SEQS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    repeat=$((seed - 1))
    tag="pion_sclip_kaiming_uniform_a${ALPHA}_e${EVERY}"
    pkl="$SAVE/data_metaworld_sequence_set${seq}_${tag}_seed${seed}_${repeat}.pkl"
    [ -f "$pkl" ] && continue
    total=$((total+1))
    args=(--env "metaworld_sequence_set$seq"
          --algorithm pion --base_algorithm ppo_agent
          --pion_init "$INIT"
          --pion_spectral_clip_alpha "$ALPHA"
          --pion_spectral_clip_every "$EVERY"
          --seed 1 --repeat_idx "$repeat"
          --experiment_id "${tag}_set${seq}_seed${seed}"
          --device cpu --learning_rate "$LR"
          --rpo_alpha 0.0 --add_diag_layer False
          --plasticity_interval 0
          --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000
          --log_interval_seconds 60
          --save_path "$SAVE")
    "$PY" main.py "${args[@]}" \
      > "$SAVE/logs/${tag}_set${seq}_seed${seed}.log" 2>&1 &
    count=$((count+1))
    if [ $((count % PARALLEL)) -eq 0 ]; then
      wait
    fi
  done
done
wait
echo "=== pion 谱裁剪 kaiming_uniform 全量跑完，共启动 $total 个 run ==="
