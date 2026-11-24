# Pion + Spectral Clipping

Pion 优化器 + 谱裁剪（spectral clipping）实验代码。

## 核心内容

- **Pion 优化器**（`pion_optimizer.py`）：隐藏层权重做保谱旋转 $W \leftarrow \exp(\eta A_{out})\,W\,\exp(\eta A_{in})$，RMS 归一化（consistent update）
- **谱裁剪**：每 `every` 步，旋转后额外做「一步 Adam 梯度下降更新谱 + clip 奇异值回初始谱 $\pm\alpha$」
- **谱更新改 Adam**：谱更新那一步从 SGD 改成 Adam（`_apply_spectral_clip`）
- **head/clip lr 分离**：输入/输出头 lr 和 clip 步 lr 可与隐藏层 lr 独立（`--pion_head_lr` / `--pion_clip_lr`）
- **taylor4 四阶展开**：旋转的 exp 近似从 taylor2 二阶扩到 taylor4 四阶（`--pion_exponential taylor4`）

## 实验脚本

| 脚本 | 内容 |
|---|---|
| `run_pion_sclip_adam8.sh` | 8 init × 4 α × 3 every × 2 lr = 192 run（谱更新 Adam 版）|
| `run_pion_sclip_hc.sh` | head/clip lr=0.0003 分离版，2 init × 4 α × 5 every = 40 run |
| `run_pion_sclip_taylor4.sh` | taylor4 四阶展开，2 init × 4 α × 3 every × 2 lr = 48 run |
| `run_pion_spectral_clip_grid.sh` | SGD 版网格（clip 空转的基线）|
| `run_pion_sclip_orthogonal.sh` | orthogonal init 24 run |
| `run_pion_sclip_kaiming_uniform_full.sh` | kaiming_uniform 全量 |

## 运行

```bash
# 单 run 示例（kaiming_normal, α=0.005, every=25000, lr=0.003）
python main.py --env metaworld_sequence_set1 --algorithm pion --base_algorithm ppo_agent \
  --pion_init kaiming_normal --pion_spectral_clip_alpha 0.005 --pion_spectral_clip_every 25000 \
  --seed 1 --repeat_idx 0 --experiment_id pion_sclip_demo \
  --device cpu --learning_rate 0.003 \
  --rpo_alpha 0.0 --add_diag_layer False --plasticity_interval 0 \
  --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000 --save_path results/pion_sclip_demo
```

## 环境

- Python + PyTorch + gymnasium
- MetaWorld（`envs/metaworld_env.py` / `envs/metaworld_env_sequences.py`）
