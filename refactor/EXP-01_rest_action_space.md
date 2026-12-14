# EXP-01：营火动作空间规范化对照实验（Phase 1 / 矛盾 3）

- **日期**：2026-12-14 ~ 2026-12-15
- **定位**：Mac MPS 小模型短跑（**方向与局部机制验证**，结论需在 19M CUDA 长跑中复验）
- **控制变量（全组一致）**：
  - 角色与进阶：`IRONCLAD`，Ascension 0
  - 环境：4 个真实 `SpireHost`（`v0.114.0`，`stdio`）
  - 模型与训练：2 层 Transformer（`d_model=128, n_heads=4, d_ff=256`），60 PPO updates，`seed=20261214`，`minibatch=512`，`lr=1e-3`，`ent_coef=0.006`
- **相关代码**：
  - Wrapper 实现：[py/spire/canonical_rest.py](file:///Users/daydream/dev/spirenet/py/spire/canonical_rest.py)（`CanonicalRestHost` / `RestNoCancelHost`）
  - 开关接入：[py/spire/train.py](file:///Users/daydream/dev/spirenet/py/spire/train.py)（`hosts.canonical_rest` / `hosts.rest_no_cancel`，默认 `False`）
  - 对比脚本：[refactor/eval_run.py](file:///Users/daydream/dev/spirenet/refactor/eval_run.py)

---

## 一、实验假设

将营火（`REST`）的 3 步人类 UI（`点锻造 → 选牌/取消 → 确认/取消`）折叠为 **1 步原子动作 + 升级预览同场对比**，可以在**关闭 `commit_select` 补丁**的前提下消除取消键自环，并改善营火决策的学习与价值估计。

---

## 二、四组对照结果（A / B / C / D）

| 对照组 | 原始日志目录 | 改动点 | 局数 | 平均层数 (后1/3) | `CycBan%` | `RestH`（营火熵） | `CSelH` | `EV` | 吞吐 (DPS) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A 组（原版基线）** | `refactor/runs/EXP-000-baseline-60u` | 2 层 UI + 全局 `commit_select=true` | 758 | 8.48 (9.55) | 0.00% | 0.120（过早坍缩） | 1.000 | -0.021 | 483.5 |
| **B 组（裸奔对照）** | `refactor/runs/EXP-001-no-commit-60u` | 2 层 UI + `commit_select=false` | 791 | 8.61 (10.09) | 0.39% | 0.999（未学动） | 0.946 | 0.152 | 674.4 |
| **D 组（消融对照）** | `refactor/runs/EXP-003-rest-no-cancel-60u` | 2 层 UI + 仅禁营火 CANCEL | 811 | 8.77 (9.96) | 0.91% | 0.807（收敛慢） | 0.912 | 0.044 | 683.8 |
| **C 组（实验组）** | `refactor/runs/EXP-002-atomic-rest-60u` | **1 层原子动作 + 升级预览同场对比**（`commit_select=false`） | **840** | **8.89** (9.77) | **0.20%** | **0.461**（健康区间） | 0.907 | **0.109** | 634.3 |

---

## 三、核心结论与设计边界

1. **机制验证成立**：
   - **C vs B**：在关闭 `commit_select` 下，营火原子动作将 `CycBan%` 腰斩（`0.39% → 0.20%`），并让 `RestH` 从纯随机（`0.999`）进入健康收敛区间（`0.461`）。
   - **C vs D（消融）**：单纯禁掉营火取消键但保留 2 层 UI（D 组），`RestH` 仍停在 `0.807` 且 `EV` 只有 `0.044`；折叠为 1 层 + 同场预览（C 组）收敛速度与价值估计明显更优。
   - **C vs A**：避免了全局 `commit_select` 在前期导致的营火熵过早坍缩（`0.120`）。
2. **确立的 MDP 设计边界**：
   - **营火（`REST`）→ 1 层原子动作**：外层选项少、需要同场对比回血与升级预览，1 层收益最大。
   - **商店（`SHOP`）→ 保持 2 层（内层禁取消）**：外层已有 5 类异构动作（买牌/遗物/药水/删牌/离开），全展开删牌会严重稀释其他大类的探索概率。
3. **局限性与后续**：
   - 本组实验为 Mac 小模型 60 updates 短跑，**仅验证局部机制与方向成立，不能直接等价于 19M 终局胜率提升**，需在后续 CUDA 19M 长跑中复验。
