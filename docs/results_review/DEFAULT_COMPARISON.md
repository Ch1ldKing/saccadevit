| 实验 | 数据与计时口径 |
|---|---|
| DOTA v1.5 | 从官方训练集筛出 1,215 张，划分为 1,093 张训练清单和 122 张验证；实际训练加载器每个配置使用 1,024 张。评测用官方验证集筛选后的 394 张，其中 109 张为原生 4K。30 轮整图对照统一采用默认学习率 3×10⁻⁴。RTX 6000 Ada，FP32 eager，单图延迟 batch 1、吞吐 batch 4。 |
| Canvas | 512² / 768² 为合成画布分类。512² 用 RTX 5090 D，768² 用 RTX 4090，均使用 BF16 CUDA Graph，单图延迟 batch 1、吞吐 batch 64。4K 迁移采用冻结的 Canvas-768 检查点，固定裁剪的主对照各用 512 张。 |
| 指标 | DOTA 为图级小车存在 AP。车辆命中率以 211 张有车图为分母。Canvas 为分类 Top-1，迁移命中率以指定目标为准。命中阈值为覆盖目标框至少一半。± 为三个训练种子的样本标准差；单种子行单独标注。 |

| DOTA v1.5 方法 | 图级 AP，394 张 (%) | 原生 4K AP，109 张 (%) | 车辆命中 (%) | 单图 p50 (ms) | 吞吐 (图/秒) | SwanLab 评测运行 |
|---|---:|---:|---:|---:|---:|---|
| ViT-Tiny/16，224²，10 轮 | 88.11 ± 4.28 | 85.95 ± 5.27 | — | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/oibgkt9x/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/zlotzdkz/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/rpddwnpl/chart) |
| ViT-Tiny/16 + Token Merging（ToMe），224²，10 轮 | 88.51 ± 3.40 | 86.00 ± 4.48 | — | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/oibgkt9x/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/zlotzdkz/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/rpddwnpl/chart) |
| ViT-Tiny/16，224²，30 轮 | 90.20 ± 2.05 | 89.18 ± 3.44 | — | 4.38 | 330 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/xt7bpaf6/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/7h3gtmkl/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/fmj2l3o5/chart) |
| ViT-Tiny/16 + Token Merging（ToMe），224²，30 轮 | 90.06 ± 2.06 | 87.49 ± 3.53 | — | 12.22 | 307 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/xt7bpaf6/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/7h3gtmkl/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/fmj2l3o5/chart) |
| ViT-Tiny/16，448²，30 轮 | 91.96 ± 1.09 | 87.01 ± 1.59 | — | 7.54 | 243 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/p2en9e0w/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hq0bih0g/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/cwz8tiem/chart) |
| ViT-Tiny/16 + Token Merging（ToMe），448²，30 轮 | 91.91 ± 1.06 | 86.43 ± 0.69 | — | 10.78 | 237 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/p2en9e0w/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hq0bih0g/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/cwz8tiem/chart) |
| SaccadeViT，无覆盖奖励，1 次注视 | 89.35 ± 1.22 | 88.47 ± 2.96 | 15.3 | 8.16 | 248 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/367v14da/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/nxsxrio5/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/d6wgmcjz/chart) |
| SaccadeViT，无覆盖奖励，2 次注视 | 89.71 ± 1.52 | 90.17 ± 1.81 | 24.8 | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/367v14da/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/nxsxrio5/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/d6wgmcjz/chart) |
| SaccadeViT，无覆盖奖励，3 次注视 | 90.75 ± 1.10 | 92.58 ± 0.84 | 32.4 | 15.90 | 191 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/367v14da/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/nxsxrio5/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/d6wgmcjz/chart) |
| 频谱残差显著性选点，复用 SaccadeViT 无覆盖奖励权重，3 次注视 | 89.38 ± 1.90 | 92.87 ± 2.55 | 20.4 | 16.58 | 183 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/367v14da/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/nxsxrio5/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/d6wgmcjz/chart) |
| 均匀随机选点，复用 SaccadeViT 无覆盖奖励权重，3 次注视 | 89.12 ± 1.08 | 90.87 ± 0.98 | 9.2 | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/367v14da/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/nxsxrio5/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/d6wgmcjz/chart) |
| SaccadeViT，覆盖奖励，1 次注视 | 91.59 ± 1.98 | 89.78 ± 0.23 | 26.2 | 8.15 | 248 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hknpykpo/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/v7nswpce/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/k5y8zk79/chart) |
| SaccadeViT，覆盖奖励，2 次注视 | 92.53 ± 1.99 | 91.66 ± 0.93 | 40.6 | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hknpykpo/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/v7nswpce/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/k5y8zk79/chart) |
| SaccadeViT，覆盖奖励，3 次注视 | 94.00 ± 1.83 | 92.89 ± 0.80 | 50.9 | 15.80 | 191 | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hknpykpo/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/v7nswpce/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/k5y8zk79/chart) |
| 频谱残差显著性选点，复用 SaccadeViT 覆盖奖励权重，3 次注视 | 91.05 ± 2.54 | 92.46 ± 2.33 | 20.4 | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hknpykpo/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/v7nswpce/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/k5y8zk79/chart) |
| 均匀随机选点，复用 SaccadeViT 覆盖奖励权重，3 次注视 | 89.78 ± 1.53 | 90.15 ± 1.05 | 9.2 | — | — | [Seed 0](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/hknpykpo/chart) / [Seed 1](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/v7nswpce/chart) / [Seed 2](https://swanlab.cn/@Ch1ldKing/saccadevit/runs/k5y8zk79/chart) |

| Canvas 画布 | 方法与局部预算 | Top-1 (%) | 单图 p50 (ms) | 吞吐 (图/秒) | SwanLab |
|---|---|---:|---:|---:|---|
| 512² | ViT-Tiny/16，原分辨率 | 59.67 | 0.82 | 3,980 | 未记录 |
| 512² | SaccadeViT，顺序，3×196 token | 59.59 | 2.48 | 5,585 | 未记录 |
| 512² | SaccadeViT，并行，3×196 token | 59.37 | 1.37 | 5,487 | 未记录 |
| 512² | SaccadeViT，并行，3×100 token | 59.18 | 1.21 | 9,850 | 未记录 |
| 512² | SaccadeViT，顺序，3×100 token | 58.93 | 2.30 | 7,229 | 未记录 |
| 512² | SaccadeViT，顺序，2×196 token | 56.51 | 1.76 | 7,493 | 未记录 |
| 512² | SaccadeViT，并行，2×196 token | 56.23 | 1.16 | 8,117 | 未记录 |
| 512² | SaccadeViT，并行，2×100 token | 56.17 | 1.12 | 12,617 | 未记录 |
| 512² | SaccadeViT，顺序，2×100 token | 55.98 | 1.64 | 9,726 | 未记录 |
| 512² | SaccadeViT，并行，3×49 token | 55.33 | 1.22 | 12,864 | 未记录 |
| 512² | SaccadeViT，顺序，3×49 token | 55.23 | 2.18 | 9,416 | 未记录 |
| 512² | SaccadeViT，并行，2×49 token | 52.50 | 1.09 | 14,312 | 未记录 |
| 512² | SaccadeViT，顺序，2×49 token | 52.42 | 1.56 | 12,256 | 未记录 |
| 512² | SaccadeViT，顺序，1×196 token | 49.32 | 1.04 | 12,099 | 未记录 |
| 512² | SaccadeViT，顺序，1×100 token | 48.81 | 0.98 | 14,864 | 未记录 |
| 512² | SaccadeViT，并行，1×196 token | 48.70 | 1.06 | 12,053 | 未记录 |
| 512² | SaccadeViT，并行，1×100 token | 48.31 | 1.00 | 14,791 | 未记录 |
| 512² | SaccadeViT，顺序，3×25 token | 47.99 | 2.16 | 12,470 | 未记录 |
| 512² | SaccadeViT，并行，3×25 token | 47.98 | 1.18 | 14,950 | 未记录 |
| 512² | SaccadeViT，顺序，1×49 token | 45.72 | 0.94 | 17,642 | 未记录 |
| 512² | SaccadeViT，顺序，2×25 token | 45.58 | 1.55 | 16,562 | 未记录 |
| 512² | SaccadeViT，并行，2×25 token | 45.58 | 1.06 | 16,649 | 未记录 |
| 512² | SaccadeViT，并行，1×49 token | 45.35 | 0.96 | 17,526 | 未记录 |
| 512² | SaccadeViT，顺序，1×25 token | 39.62 | 0.94 | 20,748 | 未记录 |
| 512² | SaccadeViT，并行，1×25 token | 39.27 | 0.96 | 20,598 | 未记录 |
| 512² | ViT-Tiny/16，224² | 34.56 | 0.66 | 17,166 | 未记录 |
| 512² | ViT-Tiny/16 + CAiT 风格邻域 Token 合并 | 33.66 | 0.64 | 19,421 | 未记录 |
| 512² | 均匀随机选点，Stage A 权重，每次 25 token，依次看 1/2/3 次 | 4.23 / 5.31 / 6.41 | — | — | 未记录 |
| 512² | 频谱残差显著性选点，Stage A 权重，每次 25 token，依次看 1/2/3 次 | 7.87 / 11.34 / 15.25 | — | — | 未记录 |
| 768² | ViT-Tiny/16，原分辨率 | 57.44 | 1.34 | 979 | 未记录 |
| 768² | SaccadeViT，顺序，3×196 token | 52.50 | 2.32 | 4,153 | 未记录 |
| 768² | SaccadeViT，顺序，3×100 token | 51.77 | 2.10 | 6,103 | 未记录 |
| 768² | SaccadeViT，顺序，2×196 token | 48.83 | 1.65 | 5,467 | 未记录 |
| 768² | SaccadeViT，顺序，2×100 token | 48.10 | 1.52 | 7,581 | 未记录 |
| 768² | SaccadeViT，顺序，3×49 token | 47.70 | 2.03 | 7,497 | 未记录 |
| 768² | SaccadeViT，顺序，2×49 token | 44.28 | 1.45 | 8,964 | 未记录 |
| 768² | SaccadeViT，顺序，1×196 token | 41.07 | 1.05 | 7,976 | 未记录 |
| 768² | SaccadeViT，顺序，1×100 token | 40.42 | 0.90 | 10,019 | 未记录 |
| 768² | SaccadeViT，顺序，3×25 token | 39.96 | 2.01 | 8,668 | 未记录 |
| 768² | SaccadeViT，顺序，2×25 token | 37.35 | 1.44 | 10,026 | 未记录 |
| 768² | SaccadeViT，顺序，1×49 token | 37.34 | 0.88 | 11,164 | 未记录 |
| 768² | SaccadeViT，顺序，1×25 token | 31.61 | 0.92 | 11,671 | 未记录 |
| 768² | ViT-Tiny/16，224² | 24.91 | 0.62 | 9,863 | 未记录 |

| Canvas 迁移画布与网格 | 方法 | Top-1 (%) | 命中 (%) | SwanLab |
|---|---|---:|---:|---|
| 768² · 14×14 | SaccadeViT，学习选点 | 39.84 ± 1.53 | 59.77 ± 0.78 | 未记录 |
| 768² · 14×14 | SaccadeViT，固定中心格 | 3.19 ± 0.69 | 0.98 ± 0.00 | 未记录 |
| 768² · 14×14 | SaccadeViT，真值中心量化至网格 | 58.07 ± 1.48 | 95.12 ± 0.00 | 未记录 |
| 768² · 14×14 | SaccadeViT，精确真值中心 | 60.74 ± 0.59 | 100.00 ± 0.00 | 未记录 |
| UHD · 14×14 | SaccadeViT，学习选点 | 2.93 ± 0.34 | 2.80 ± 0.30 | 未记录 |
| UHD · 14×14 | SaccadeViT，固定中心格 | 1.17 ± 0.52 | 0.00 ± 0.00 | 未记录 |
| UHD · 14×14 | SaccadeViT，真值中心量化至网格 | 8.72 ± 0.30 | 9.38 ± 0.00 | 未记录 |
| UHD · 14×14 | SaccadeViT，精确真值中心 | 60.87 ± 0.60 | 100.00 ± 0.00 | 未记录 |
| UHD · 28×28 | SaccadeViT，学习选点 | 10.94 ± 0.20 | 12.76 ± 0.49 | 未记录 |
| UHD · 28×28 | SaccadeViT，固定中心格 | 1.24 ± 0.63 | 0.00 ± 0.00 | 未记录 |
| UHD · 28×28 | SaccadeViT，真值中心量化至网格 | 29.17 ± 1.39 | 33.20 ± 0.00 | 未记录 |
| UHD · 28×28 | SaccadeViT，精确真值中心 | 60.87 ± 0.60 | 100.00 ± 0.00 | 未记录 |
| UHD，seed 0 | ViT-Tiny/16，224² | 1.37 | — | 未记录 |
| UHD，seed 0 | SaccadeViT，紧凑采样 | 3.12 | 3.12 | 未记录 |
| UHD，seed 0 | SaccadeViT，放大目标和裁剪 | 22.85 | 31.45 | 未记录 |

![DOTA 与 Canvas 的准确率–吞吐 Pareto 前沿](comparison_pareto.png)

![DOTA 分类 AP 与车辆命中率](comparison_dota.png)

![Canvas 准确率、吞吐与 4K 迁移对照](comparison_canvas.png)

![真实 DOTA 测试图、整图基线和 SaccadeViT 的实际注视窗口](comparison_examples.png)
