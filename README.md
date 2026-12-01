# Pion + BCD-Pion Block 3（可学习谱 + 全局谱裁剪）

Pion 优化器 + 谱裁剪实验代码，现已加入 **BCD-Pion Block 3**（可学习奇异值谱 + 全局 $[\sigma_{\min},\sigma_{\max}]$ 裁剪）。

## 核心内容

- **Pion 优化器**（`pion_optimizer.py`）：隐藏层权重做保谱旋转 $W \leftarrow \exp(\eta A_{out})\,W\,\exp(\eta A_{in})$，RMS 归一化（consistent update）
- **可学习谱 + 全局谱裁剪（BCD-Pion Block 3，新增）**：每 $K_s$ 步对旋转后的 $W$ 做 SVD，用链式法则的精确谱梯度 $g_s = \mathrm{diag}(U^\top G V)$ 只沿奇异值方向更新 $s \leftarrow s - \eta_s g_s$（$U,V$ 固定），再 clip 到全局区间 $[\sigma_{\min},\sigma_{\max}]$。下界 $\sigma_{\min}>0$ 防有效秩坍缩、上界 $\sigma_{\max}$ 防范数爆炸
- **旧版 ±α 谱裁剪（legacy）**：每 `every` 步「一步 Adam 梯度下降更新 + clip 奇异值回初始谱 $\pm\alpha$」（`--pion_spectral_clip_alpha`，与 `spectrum_mode` 互斥）
- **head/clip lr 分离**：输入/输出头 lr 和谱更新步 lr 可与隐藏层 lr 独立（`--pion_head_lr` / `--pion_clip_lr`）
- **taylor4 四阶展开**：旋转的 exp 近似从 taylor2 二阶扩到 taylor4 四阶（`--pion_exponential taylor4`）

## 可学习谱（Block 3）参数

| 参数 | 含义 | 取值 |
|---|---|---|
| `--pion_spectrum_mode` | 谱模式：`fixed`（不更新）/ `learnable`（更新+裁剪）/ `learnable_noclip`（更新不裁剪） | 默认 `fixed` |
| `--pion_sigma_min` | 谱下界（绝对值，orthogonal init 下 $\sigma_{\mathrm{init}}=1$） | 如 0.1 / 0.2 / 0.5 |
| `--pion_sigma_max` | 谱上界（绝对值） | 如 1.5 / 2.5 / 4.0 |
| `--pion_spectral_clip_every` | 谱更新周期 $K_s$ | 1 / 5 / 10 |
| `--pion_clip_lr` | 谱学习率 $\eta_s$ | 如 0.0002（=0.1η） |

> `--pion_spectrum_mode` 与旧版 `--pion_spectral_clip_alpha` 互斥，同时设置会报错。旧版是"每个奇异值夹回自身初始值 ±α 带"，新版是"全局 $[\sigma_{\min},\sigma_{\max}]$ 窗口 + 精确谱梯度"，二者语义不同。

## 实验脚本

| 脚本 | 内容 |
|---|---|
| `run_bcdp_stageB_tier1.sh` | BCD-Pion Block 3 主网格：Ks×σmin×σmax = 27 + 2 基线 = 29 config × 3 seed = **87 run** |
| `run_bcdp_stageB_tier2.sh` | 谱学习率 ηs 精扫：4 值 × 3 seed = **12 run** |
| `run_pion_sclip_adam8.sh` | （legacy）8 init × 4 α × 3 every × 2 lr = 192 run（谱更新 Adam 版） |
| `run_pion_sclip_hc.sh` | （legacy）head/clip lr=0.0003 分离版，2 init × 4 α × 5 every = 40 run |
| `run_pion_sclip_taylor4.sh` | （legacy）taylor4 四阶展开，2 init × 4 α × 3 every × 2 lr = 48 run |
| `run_pion_spectral_clip_grid.sh` | （legacy）SGD 版网格（clip 空转的基线） |
| `run_pion_sclip_orthogonal.sh` | （legacy）orthogonal init 24 run |
| `run_pion_sclip_kaiming_uniform_full.sh` | （legacy）kaiming_uniform 全量 |

## 运行

```bash
# BCD-Pion Block 3 单 run 示例（learnable, Ks=5, σmin=0.2, σmax=2.5, ηs=0.0002）
python main.py --env metaworld_sequence_set1 --algorithm pion --base_algorithm ppo_agent \
  --pion_init orthogonal \
  --pion_spectrum_mode learnable --pion_sigma_min 0.2 --pion_sigma_max 2.5 \
  --pion_spectral_clip_every 5 --pion_clip_lr 0.0002 \
  --seed 1 --repeat_idx 0 --experiment_id bcdp_B_demo \
  --device cpu --learning_rate 0.002 \
  --rpo_alpha 0.0 --add_diag_layer False --plasticity_interval 0 \
  --eval_freq 25000 --task_eval_episodes 10 --save_freq 25000 --save_path results/bcdp_B_demo
```

## 环境

- Python + PyTorch + gymnasium
- MetaWorld（`envs/metaworld_env.py` / `envs/metaworld_env_sequences.py`）
