#!/usr/bin/env bash
# Pion + 谱裁剪（Spectral Clipping）网格搜索：6 init × 3 alpha × 2 间隔 = 36 run。
# 只跑 set1 × seed1。alpha ∈ {0.05, 0.1, 0.2}，间隔 spectral_clip_every ∈ {50k, 100k}。
# 配置对齐 pion 原版（taylor2 + bilateral + RMS 0.2 + 无动量，lr=0.003，orthogonal 之外用指定 init）。
# 16 并行 × 2 线程，断点续跑（pkl 存在跳过）。无 wandb。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

INITS=(xavier_normal xavier_uniform kaiming_normal kaiming_uniform uniform normalized_uniform)
ALPHAS=(0.05 0.1 0.2)
EVERYS=(50000 100000)
SAVE="results/pion_spectral_clip_grid"
mkdir -p "$SAVE/logs"

total=0
count=0
for init in "${INITS[@]}"; do
  for alpha in "${ALPHAS[@]}"; do
    for every in "${EVERYS[@]}"; do
      tag="pion_sclip_${init}_a${alpha}_e${every}"
      pkl="$SAVE/data_metaworld_sequence_set1_${tag}_seed1_0.pkl"
      [ -f "$pkl" ] && continue
      total=$((total+1))
      args=(--env "metaworld_sequence_set1"
            --algorithm pion --base_algorithm ppo_agent
            --pion_init "$init"
            --pion_spectral_clip_alpha "$alpha"
            --pion_spectral_clip_every "$every"
            --seed 1 --repeat_idx 0
            --experiment_id "$tag"
            --device cpu --learning_rate 0.003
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
wait
echo "=== pion 谱裁剪网格搜索跑完，共启动 $total 个 run ==="
