# EXP-02：宏观/微观时间尺度解耦对照实验（Phase 2 / 矛盾 1）

- **日期**：2026-12-15
- **定位**：Mac MPS 小模型短跑（**方向与局部机制验证**，结论需在 19M CUDA 长跑中复验）
- **控制变量（全组一致，基于 `EXP-01` C 组）**：
  - 角色与进阶：`IRONCLAD`，Ascension 0
  - 环境：4 个真实 `SpireHost`（`v0.114.0`，`stdio`），`canonical_rest=true`，`commit_select=false`，`cycle_ban=true`
  - 模型与训练：2 层 Transformer（`d_model=128, n_heads=4, d_ff=256`），60 PPO updates，`seed=20261214`，`segment_len=128`，`minibatch=512`，`lr=1e-3`，`ent_coef=0.006`
- **相关代码与配置**：
  - 分层 GAE 实现：[py/spire/rollout.py](file:///Users/daydream/dev/spirenet/py/spire/rollout.py#L985-L1018)（`_gae_macro_micro` / `stitch_segments`）
  - 配置文件：[exp02_macro_micro_60u.json](file:///Users/daydream/dev/spirenet/refactor/exp02_macro_micro_60u.json)、[exp02_macro_micro_stitch_60u.json](file:///Users/daydream/dev/spirenet/refactor/exp02_macro_micro_stitch_60u.json)
  - 对比脚本：[refactor/eval_run.py](file:///Users/daydream/dev/spirenet/refactor/eval_run.py)

---

## 一、实验假设

将扁平时间线 GAE 切换为 **Semi-MDP 分层 GAE（`macro_micro=true`）**——微观流在每场战斗结束时截断（不再吸收远期随机暴毙的方差），宏观流将整场战斗折叠为单步转移（拉长营火/选牌/商店等构筑决策的信用分配视野）——可以在不改动网络结构与奖励函数的前提下，显著提升价值估计质量（`EV`）与宏观决策收敛表现。

同时验证 `stitch_segments=true`（跨 128 步 segment 边界缝合同一局轨迹）对宏观流与稳定性的额外影响。

---

## 二、三组对照结果（Base / A / B）

| 对照组 | 原始日志目录 | 改动点 | 局数 | 平均层数 (`AvgFl`) | 后 1/3 (`TailFl`) | 最高层 (`MaxFl`) | `CycBan%` | 总熵 (`Ent`) | 营火熵 (`RestH`) | 选牌熵 (`CSelH`) | 解释方差 (`EV`) | 吞吐 (`DPS`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base（`EXP-01` C 组）** | `refactor/runs/EXP-002-atomic-rest-60u` | `macro_micro=false`, `stitch=false` | 840 | 8.89 | 9.77 | 17 | 0.20% | 0.97 | 0.461 | 0.907 | 0.109 | 634.3 |
| **A 组（分层 GAE）** | `refactor/runs/EXP-02-macro-micro-60u` | **`macro_micro=true`**, `stitch=false` | 812 | 8.86 | 9.88 | **22** | 0.30% | 0.96 | **0.507** | **0.761** | **0.188** | 641.7 |
| **B 组（分层 + 缝合）** | `refactor/runs/EXP-02-macro-micro-stitch-60u` | **`macro_micro=true`, `stitch=true`** | 747 | **8.99** | **10.05** | 21 | **0.20%** | 1.18 | **0.171** ⚠️ | 0.989 | **0.343** | **672.4** |

---

## 三、核心结论与推进策略

1. **`macro_micro=true`（A 组）机制成立，建议保留为新基线**：
   - **价值估计大涨**：`EV` 从 `0.109 → 0.188`（+72%），证实战斗边界截断有效降低了价值目标的噪声。
   - **宏观选牌开始收敛**：`CSelH` 首次从 `0.907` 降至 `0.761`（此前 `EXP-01` 四组均停在 `0.907~1.000`），且 `MaxFl` 从 `17` 提升至 `22`、`TailFl` 升至 `9.88`。
   - **零副作用**：`RestH`（`0.507`）、总熵（`0.96`）、吞吐（`641.7 DPS`）均保持健康。
2. **`stitch_segments=true`（B 组）为双刃剑，暂不默认开启，列入 19M 长跑头号复验项**：
   - 跨 128 步边界缝合后，`EV` 进一步跃升至 `0.343`，`AvgFl / TailFl` 达到 `8.99 / 10.05`；
   - 但在 60u 小模型短跑中暴露出早期波动风险：`RestH` 迅速跌至 `0.171`（接近过早坍缩），`CSelH` 反弹至 `0.989`。
   - **判断**：长线大 batch 训练下探索更充分，`stitch_segments=true` 的上限可能更高，但本地短跑阶段先以更稳健的 **A 组** 作为后续实验基线。
