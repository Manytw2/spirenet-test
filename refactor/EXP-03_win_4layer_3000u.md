# EXP-03：4 层模型中长线对照实验（Windows RTX 4060 / 3,000 updates）

- **日期**：2026-12-15
- **硬件与定位**：Windows 11 + RTX 4060 Laptop GPU (8GB) + i7-14700HX（12 并发 `SpireHost`），**307 万步中长线真伪复验**（约 `EXP-01/02` 60u 短跑的 50 倍规模）
- **控制变量（A / B / C 全组一致）**：
  - 角色与进阶：`IRONCLAD`，Ascension 0
  - 游戏版本：官方 `v0.114.0`（`sts2.dll` SHA256 `ddceb879...`，零差异词表）
  - 模型与训练：4 层 Transformer（`d_model=256, n_layers=4, n_heads=4, d_ff=512, d_id=64, d_cond=64, d_static=128`），`3,000` PPO updates（`iteration_samples=1024`，约 `3.07M` 步），`seed=20261214`，`segment_len=128`，`minibatch=512`，`lr=1e-3`，`ent_coef=0.006`
- **配置文件与脚本**：
  - [exp03_win_A_baseline_3000u.json](file:///Users/daydream/dev/spirenet/refactor/exp03_win_A_baseline_3000u.json)
  - [exp03_win_B_opt_3000u.json](file:///Users/daydream/dev/spirenet/refactor/exp03_win_B_opt_3000u.json)
  - [exp03_win_C_opt_stitch_3000u.json](file:///Users/daydream/dev/spirenet/refactor/exp03_win_C_opt_stitch_3000u.json)
  - [run_exp03_overnight.ps1](file:///Users/daydream/dev/spirenet/refactor/run_exp03_overnight.ps1)

---

## 一、实验目的

将 `EXP-01`（营火 1 层原子动作）与 `EXP-02`（`macro_micro` 分层 GAE 及 `stitch_segments` 争议项）放进 **4 层模型 × 3,000 updates** 的中长线训练中，直接与**作者原版基线**同台对照，验证：
1. 优化组合在中长线是否能带来决定性的爬塔与稳定性收益；
2. `stitch_segments=true` 在中长线究竟是真收益还是方差放大器。

---

## 二、三组最终战果（A / B / C）

| 对照组 | 核心配置 | 局数 (`Eps`) | 平均层数 (`AvgFl`) | 后 1/3 (`TailFl`) | 最高层 (`MaxFl`) | 进二幕 (`≥18层`) | 进三幕 (`≥35层`) | 通关 (`WIN`) | `CycBan%` | 总熵 (`Ent`) | 选牌熵 (`CSelH`) | 解释方差 (`EV`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A 组（原版基线）** | `commit_select=true`, `canonical_rest=false`, `macro_micro=false` | 59,600 | 6.12 | **2.00** 💥 | 43 | 964 (1.62%) | 9 (0.015%) | 0 | 0.01% | 0.21 | 0.726 | 0.515 |
| **B 组（优化主线）** | **`canonical_rest=true`, `commit_select=false`, `macro_micro=true`**, `stitch=false` | 23,990 | **16.52** 🏆 | **18.97** 🏆 | **50** | **4,666 (19.45%)** 🏆 | 179 (0.75%) | **2** 🏆 | **0.00%** | 0.24 | **0.079** | **0.678** 🏆 |
| **C 组（+ 跨段缝合）** | B 组 + **`stitch_segments=true`** | 24,756 | 15.81 | 17.89 | **50** | 4,258 (17.20%) | **208 (0.84%)** | 1 | 0.09% | 0.29 | 0.117 | 0.392 |

---

## 三、核心结论

1. **B 组（`canonical_rest + macro_micro`）全面夺冠，确立为正式新基线**：
   - **根治长线崩盘**：原版 A 组在中后期发生策略崩盘，后 1/3 均值跌至 `2.00` 层；B 组全程稳步抬升，后 1/3 均值达到 **`18.97` 层**（稳定打穿一幕 Boss 进二幕），全期平均 **`16.52` 层（A 组的 2.7 倍）**。
   - **跨幕能力暴涨**：进二幕比例从 `1.62%` 飙升至 **`19.45%`（12 倍）**，进三幕比例从 `0.015%` 飙升至 **`0.75%`（50 倍）**，最高打到三幕最终 Boss（50 层）。
   - **零死循环 + 最高价值估计**：23,990 局内 `CycBan% = 0.00%`，`EV` 达到三组最高的 **`0.678`**，`CSelH` 干净收敛至 `0.079`。
2. **`stitch_segments=true`（C 组）正式淘汰**：
   - 在 3,000 updates 中长线上，C 组虽然同样避免了崩盘，但在平均层数（`15.81 vs 16.52`）、后 1/3 层数（`17.89 vs 18.97`）、进二幕率（`17.20% vs 19.45%`）和价值解释方差（`0.392 vs 0.678`）上全面弱于 B 组。
   - **决策**：保持 `stitch_segments=false`。
