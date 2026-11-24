#!/usr/bin/env bash
# Pion + 谱裁剪（谱更新用 Adam）：8 init × 4 α × 3 every × 2 lr = 192 run，set1 × seed1。
# α ∈ {0.001,0.005,0.01,0.05}，every ∈ {25k,50k,100k}，lr ∈ {0.001,0.003}。
# 8 init：kaiming_normal/uniform + xavier_normal/uniform + uniform/normalized_uniform + orthogonal g1/g2。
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
LRS=("0.003:lr003" "0.001:lr001")
SAVE="results/pion_sclip_adam8"
mkdir -p "$SAVE/logs"

# init 定义：名字 + pion_init 参数（orthogonal 用 gain 区分 g1/g2）
INITS=(
  "kaiming_normal:--pion_init kaiming_normal"
  "kaiming_uniform:--pion_init kaiming_uniform"
  "xavier_normal:--pion_init xavier_normal"
  "xavier_uniform:--pion_init xavier_uniform"
  "uniform:--pion_init uniform"
  "normalized_uniform:--pion_init normalized_uniform"
  "orth_g1:--pion_init orthogonal --pion_init_gain 1.0"
  "orth_g2:--pion_init orthogonal --pion_init_gain 1.4142135623730951"
)

total=0
count=0
for entry in "${INITS[@]}"; do
  itag=${entry%%:*}; iargs=${entry#*:}
  for lrpair in "${LRS[@]}"; do
    lr=${lrpair%%:*}; lrtag=${lrpair##*:}
    for alpha in "${ALPHAS[@]}"; do
      for every in "${EVERYS[@]}"; do
        tag="pion_sclip_adam_${itag}_${lrtag}_a${alpha}_e${every}"
        pkl="$SAVE/data_metaworld_sequence_set1_${tag}_seed1_0.pkl"
        [ -f "$pkl" ] && continue
        total=$((total+1))
        args=(--env "metaworld_sequence_set1"
              --algorithm pion --base_algorithm ppo_agent
              $iargs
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
echo "=== pion 谱裁剪(Adam) 8 init × 4 α × 3 every × 2 lr 跑完，共启动 $total 个 run ==="
