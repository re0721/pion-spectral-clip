#!/usr/bin/env bash
# Pion + 谱裁剪，orthogonal 初始化（gain=1 和 gain=sqrt2）× lr(0.003/0.0003) × 3α × 2间隔 = 24 run。
# 谱更新沿用 lr 共用（每 every 步 W←W−lr·G 再 clip）。set1 × seed1。
# 16 并行 × 2 线程，断点续跑（pkl 存在跳过）。无 wandb（CSV 已全局关闭）。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

# orthogonal gain：1 和 sqrt(2)，对应奇异值全 1 / 全 sqrt2
GAINS=(1.0 1.4142135623730951)
GTAGS=(g1 g2)
LRS=("0.003:lr003" "0.0003:lr0003")
ALPHAS=(0.05 0.1 0.2)
EVERYS=(50000 100000)
SAVE="results/pion_sclip_orthogonal_grid"
mkdir -p "$SAVE/logs"

total=0
count=0
for gi in 0 1; do
  gain=${GAINS[$gi]}; gtag=${GTAGS[$gi]}
  for lrpair in "${LRS[@]}"; do
    lr=${lrpair%%:*}; lrtag=${lrpair##*:}
    for alpha in "${ALPHAS[@]}"; do
      for every in "${EVERYS[@]}"; do
        tag="pion_sclip_ortho_${gtag}_${lrtag}_a${alpha}_e${every}"
        pkl="$SAVE/data_metaworld_sequence_set1_${tag}_seed1_0.pkl"
        [ -f "$pkl" ] && continue
        total=$((total+1))
        args=(--env "metaworld_sequence_set1"
              --algorithm pion --base_algorithm ppo_agent
              --pion_init orthogonal --pion_init_gain "$gain"
              --pion_spectral_clip_alpha "$alpha"
              --pion_spectral_clip_every "$every"
              --seed 1 --repeat_idx 0
              --experiment_id "$tag"
              --device cpu --learning_rate "$lr"
              --rpo_alpha 0.0 --add_diag_layer False
              --plasticity_interval 0
              --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000
              --log_interval_seconds 60
              --save_path "$SAVE")
        "$PY" main.py "${args[@]}" \
          > "$SAVE/logs/${tag}.log" 2>&1 &
        count=$((count+1))
        if [ $((count % PARALLEL)) -eq 0 ]; then
          wait
        fi
      done
    done
  done
done
wait
echo "=== pion 谱裁剪 orthogonal 网格跑完，共启动 $total 个 run ==="
