#!/usr/bin/env bash
# BCD-Pion Stage B Tier 2：谱学习率 ηs 精扫（在 Tier 1 最优谱窗口上）。
# 固定 Ks / sigma_min / sigma_max 为 Tier 1 最优值（TODO：Tier 1 跑完替换下面三个锚点），
# 扫 ηs ∈ {0.05, 0.1, 0.2, 0.5} × η = {0.0001, 0.0002, 0.0004, 0.001}。
# = 4 config × 3 seed = 12 run。长序列 metaworld_sequence_set1（10 任务）。
# 16 并行 × 2 线程，断点续跑。无 wandb（CSV 已全局关闭）。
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
# TODO: Tier 1 跑完后，把下面三个锚点换成 Tier 1 最优值（论文默认 Ks=5, smin=0.2, smax=2.5）。
KS=5
SMIN=0.2
SMAX=2.5

ETA_S_RATIOS=(0.05 0.1 0.2 0.5)
SEEDS=(1 2 3)
SAVE="results/bcdpion_stageB_tier2"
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
for ratio in "${ETA_S_RATIOS[@]}"; do
  eta_s=$(awk -v a="$LR" -v b="$ratio" 'BEGIN{printf "%.6f", a*b}')
  rtag=$(awk -v b="$ratio" 'BEGIN{gsub(/\./,"_",b); printf "%s", b}')   # 0.05 -> 0_05
  for seed in "${SEEDS[@]}"; do
    tag="bcdp_B_Ks${KS}_smin${SMIN}_smax${SMAX}_etas${rtag}_seed${seed}"
    pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
    [ -f "$pkl" ] && continue
    total=$((total+1))
    "$PY" main.py "${COMMON[@]}" \
          --pion_spectrum_mode learnable \
          --pion_sigma_min "$SMIN" --pion_sigma_max "$SMAX" \
          --pion_spectral_clip_every "$KS" --pion_clip_lr "$eta_s" \
          --seed "$seed" --repeat_idx 0 --experiment_id "$tag" \
      > "$SAVE/logs/${tag}.log" 2>&1 &
    count=$((count+1))
    if [ $((count % PARALLEL)) -eq 0 ]; then
      wait
    fi
  done
done
wait
echo "=== BCD-Pion Stage B Tier2 跑完，共启动 $total 个 run ==="
