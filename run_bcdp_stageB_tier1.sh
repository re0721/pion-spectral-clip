#!/usr/bin/env bash
# BCD-Pion Stage B（方案 B 原位）：可学习谱 + 全局 [sigma_min, sigma_max] 裁剪（Block 3）。
# Tier 1 主网格：Ks × sigma_min × sigma_max = 3×3×3 = 27 config + 2 基线(fixed / learnable_noclip)
#             = 29 config × 3 seed = 87 run。
# 聚焦新组件：η=0.002、c=0.2、无动量、orthogonal init（σ_init=1，故 sigma_min/sigma_max 为绝对值）
#             固定；谱学习率 ηs=0.1η 固定（Tier 1）。长序列 metaworld_sequence_set1（10 任务）× seed1/2/3。
# 16 并行 × 2 线程，断点续跑（pkl 存在跳过）。无 wandb（CSV 已全局关闭）。
# 停止：先 kill 本脚本 bash，再 kill python（避免 wait 提前返回继续 spawn）。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

LR=0.002
# 谱学习率 ηs = 0.1 * η（论文建议 ηs≈0.1η）。改 LR 时记得同步改这里。
ETA_S=0.0002

KSS=(1 5 10)
SMINS=(0.1 0.2 0.5)
SMAXS=(1.5 2.5 4.0)
SEEDS=(1 2 3)
SAVE="results/bcdpion_stageB_tier1"
mkdir -p "$SAVE/logs"

COMMON=(--env "metaworld_sequence_set1"
        --algorithm pion --base_algorithm ppo_agent
        --pion_init orthogonal
        --device cpu --learning_rate "$LR"
        --rpo_alpha 0.0 --add_diag_layer False
        --plasticity_interval 0
        --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000
        --log_interval_seconds 60
        --save_path "$SAVE")

total=0
count=0
for Ks in "${KSS[@]}"; do
  for smin in "${SMINS[@]}"; do
    for smax in "${SMAXS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        tag="bcdp_B_Ks${Ks}_smin${smin}_smax${smax}_seed${seed}"
        pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
        [ -f "$pkl" ] && continue
        total=$((total+1))
        "$PY" main.py "${COMMON[@]}" \
              --pion_spectrum_mode learnable \
              --pion_sigma_min "$smin" --pion_sigma_max "$smax" \
              --pion_spectral_clip_every "$Ks" --pion_clip_lr "$ETA_S" \
              --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
          > "$SAVE/logs/${tag}.log" 2>&1 &
        count=$((count+1))
        if [ $((count % PARALLEL)) -eq 0 ]; then
          wait
        fi
      done
    done
  done
done

# 2 个基线（谱更新周期 Ks 用锚点 5、谱学习率 ηs 用锚点 0.1η）：
#   fixed             = 原版 pion 固定谱（不更新谱，spectrum_mode 默认 fixed）
#   learnable_noclip  = 可学习谱但不裁剪（sigma_min=0, sigma_max=+inf 等价）
for seed in "${SEEDS[@]}"; do
  tag="bcdp_B_fixed_seed${seed}"
  pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
  if [ ! -f "$pkl" ]; then
    total=$((total+1))
    "$PY" main.py "${COMMON[@]}" \
          --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
      > "$SAVE/logs/${tag}.log" 2>&1 &
    count=$((count+1))
    [ $((count % PARALLEL)) -eq 0 ] && wait
  fi

  tag="bcdp_B_learnable_noclip_seed${seed}"
  pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
  if [ ! -f "$pkl" ]; then
    total=$((total+1))
    "$PY" main.py "${COMMON[@]}" \
          --pion_spectrum_mode learnable_noclip \
          --pion_spectral_clip_every 5 --pion_clip_lr "$ETA_S" \
          --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
      > "$SAVE/logs/${tag}.log" 2>&1 &
    count=$((count+1))
    [ $((count % PARALLEL)) -eq 0 ] && wait
  fi
done
wait
echo "=== BCD-Pion Stage B Tier1 跑完，共启动 $total 个 run ==="
