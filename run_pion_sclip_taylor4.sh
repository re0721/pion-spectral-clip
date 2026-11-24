#!/usr/bin/env bash
# Pion + 谱裁剪（谱更新用 Adam），taylor 四阶展开，lr 一致（head/clip = 隐藏层）。
# 2 init（kaiming_normal/uniform）× 4 α × 3 every × 2 lr = 48 run，set1 × seed1。
# α ∈ {0.001,0.005,0.01,0.05}，every ∈ {25k,50k,100k}，lr ∈ {0.003,0.0003}。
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
EVERYS=(25000 50000 100000)
LRS=("0.003:lr003" "0.0003:lr0003")
SAVE="results/pion_sclip_taylor4"
mkdir -p "$SAVE/logs"

INITS=(
  "kaiming_normal:--pion_init kaiming_normal"
  "kaiming_uniform:--pion_init kaiming_uniform"
)

total=0
count=0
for entry in "${INITS[@]}"; do
  itag=${entry%%:*}; iargs=${entry#*:}
  for lrpair in "${LRS[@]}"; do
    lr=${lrpair%%:*}; lrtag=${lrpair##*:}
    for alpha in "${ALPHAS[@]}"; do
      for every in "${EVERYS[@]}"; do
        tag="pion_sclip_taylor4_${itag}_${lrtag}_a${alpha}_e${every}"
        pkl="$SAVE/data_metaworld_sequence_set1_${tag}_0.pkl"
        [ -f "$pkl" ] && continue
        total=$((total+1))
        args=(--env "metaworld_sequence_set1"
              --algorithm pion --base_algorithm ppo_agent
              $iargs
              --pion_exponential taylor4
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
echo "=== pion 谱裁剪(taylor4) 2 init x 4 α x 3 every x 2 lr 跑完，共启动 $total 个 run ==="
