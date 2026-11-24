#!/usr/bin/env bash
# Pion + 谱裁剪（谱更新用 Adam），head/clip lr 与隐藏层 lr 分离。
# 2 init（kaiming_normal / kaiming_uniform）× 4 α × 5 every = 40 run，set1 × seed1。
# lr：隐藏层旋转 0.003，输入/输出头 0.0003，clip 梯度步 0.0003。
# α ∈ {0.001,0.005,0.01,0.05}，every ∈ {5k,10k,25k,50k,100k}。
# 16 并行 × 2 线程，断点续跑。无 wandb。
set -u
PY="D:/anaconda/envs/parseval/python.exe"
PARALLEL=16
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export BLIS_NUM_THREADS=2

ALPHAS=(0.001 0.005 0.01 0.05)
EVERYS=(5000 10000 25000 50000 100000)
SAVE="results/pion_sclip_hc"
mkdir -p "$SAVE/logs"

INITS=(
  "kaiming_normal:--pion_init kaiming_normal"
  "kaiming_uniform:--pion_init kaiming_uniform"
)

total=0
count=0
for entry in "${INITS[@]}"; do
  itag=${entry%%:*}; iargs=${entry#*:}
  for alpha in "${ALPHAS[@]}"; do
    for every in "${EVERYS[@]}"; do
      tag="pion_sclip_hc_${itag}_a${alpha}_e${every}"
      pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
      [ -f "$pkl" ] && continue
      total=$((total+1))
      args=(--env "metaworld_sequence_set1"
            --algorithm pion --base_algorithm ppo_agent
            $iargs
            --pion_spectral_clip_alpha "$alpha"
            --pion_spectral_clip_every "$every"
            --seed 1 --repeat_idx 0
            --experiment_id "$tag"
            --device cpu --learning_rate 0.003
            --pion_head_lr 0.0003 --pion_clip_lr 0.0003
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
echo "=== pion 谱裁剪(head/clip lr=0.0003) 2 init x 4 α x 5 every 跑完，共启动 $total 个 run ==="
