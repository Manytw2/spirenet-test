# SpireNet 防坍缩与训练健康度观测体系（Health & Anti-Collapse Observability）

> **核心设计原则**：**不预设“高手玩法”的人为先验**（不规定牌组厚度、选牌率或路线配比），完全尊重模型自主学出的策略分布；观测体系唯一的目标是**及时发现病态策略坍缩（Mode Collapse）、多角色混训下的静默坍缩、Critic 扁平化与更新失稳**。

---

## 一、三大观测维度与诊断逻辑

### 1. 全决策界面防坍缩雷达（条件熵 + 边缘分布成对监控）
单看某一步的策略熵（`NormH`）容易误判：
- **健康收敛**：残血 99% 回血、满血 99% 敲牌 → **单步条件熵低（果断），但全局边缘分布均衡（不偏科）**。
- **病态坍缩**：不管什么局面都 99% 回血 → **单步条件熵低 + 全局边缘分布单边倒（锁死了）**。
- **尚未学会**：什么局面都随机乱点 → **单步条件熵与边缘分布都高**。

因此，Actor 侧模块 `HealthStats`（[py/spire/health.py](../py/spire/health.py)）对每个决策界面同时记录：
1. **单步归一化条件熵** `norm_ent` = $H(\pi(\cdot \mid s)) / \ln(|A_{\text{valid}}|)$（仅统计 $|A_{\text{valid}}| \ge 2$ 的有效决策步）；
2. **语义动作边缘分布** `buckets` 与最大动作垄断度 `top1`；
3. 全部按 **全局（`overall`）** 与 **分角色（`by_lineup`）** 两层聚合，防止六角色混训时均值掩盖单个角色（如愚者）的静默坍缩。

| 决策界面 | 语义边缘桶（`buckets`） | 健康预期 / 告警规则 |
| :--- | :--- | :--- |
| **`REST`（营火）** | `heal` / `smith`（自动兼容 `canonical_rest` 的 `SELECT_CARD`） / `other_opt` / `proceed` | 监测单边锁死：`NormH < 0.15` 且 `Top1 >= 95%`（`n >= 30`）触发 `MODE_COLLAPSE` |
| **`CARD_REWARD`（选牌）** | `pick` / `skip` / `alt` / `proceed` | 同上（防无脑全拿或无脑全跳） |
| **`SHOP`（商店）** | `buy_card` / `buy_relic` / `buy_potion` / `buy_removal` / `proceed` | 同上（防进店直接离开或只买单一品类） |
| **`MAP`（地图选路）** | `monster` / `elite` / `unknown` / `rest` / `shop` / `treasure` / `boss` / `ancient` | 同上（防苟活坍缩、全程躲精英） |
| **`COMBAT`（战斗内）** | `play_card` / `use_potion` / `discard_potion` / `end_turn_zero_e` / `end_turn_with_e` | 同上（兼顾监测“有费不打直接过”与“死攒药水”） |
| **`EVENT`（事件）** | `opt_0` / `opt_1` / `opt_2` / `opt_3p` / `proceed` | 同上（防无脑只点第一个选项 `opt_0`） |
| **`TREASURE`（宝箱）** | `open_chest` / `take_relic` / `skip` / `proceed` | **合理单边收敛豁免**：自然学会 100% 拿遗物不报坍缩；仅当 `skip > 10%` 触发 `TREASURE_SKIP` |
| **`CARD_SELECT`（选牌/删牌）** | `select` / `confirm` / `cancel` / `skip` | 配合 `RemovalClassifier`（`RemCan%` / `Junk%`）共同体检 |

### 2. 上游优化与 Critic 健康度（坍缩前兆）
- **Critic 区分度**：`learner` 记录 `explained_variance`、`explained_variance_by_kind` 与 **`value_std`**；当 `value_std < 1e-3` 时触发 `CRITIC_FLAT` 告警（Critic 输出扁平化往往是策略坍缩的前兆）。
- **PPO 步长稳定性**：监控 `clipfrac`（`> 0.25` 告警 `HIGH_CLIPFRAC`）与 `approx_kl`（`> 0.05` 告警 `HIGH_KL`），防止单次更新步子过猛把策略踹入不可逆局部极值。

### 3. 生存分布与死亡资源审计（结果侧印证）
- **分层生存分布**：统计 `P10 / P50 / P90` 层数、`Act 2 / Act 3` 通过率、Top 致死敌人。
- **死亡时资源留存**：按角色统计死亡局平均留存金币 `death_gold_mean` 与未喝药水数 `death_potions_mean`，用于交叉印证商店与药水策略是否发生退化。

---

## 二、代码接入点与使用方式

- **核心模块**：[py/spire/health.py](../py/spire/health.py)
  - `HealthStats`：Actor 侧零字符串分配轻量计数器；
  - `merge_health_stats`：Supervisor 侧聚合，写入 `metrics.jsonl` 的 `train` 记录 `health` 字段；
  - `analyze_run_health` / `format_health_report`：离线分析与终端告警渲染。
- **链路接入**：
  - [py/spire/actor.py](../py/spire/actor.py)：每步 `record_step`、死亡 `record_death`、周期上报 `"health"`；
  - [py/spire/train.py](../py/spire/train.py)：`train` 记录合并输出 `"health"`；
  - [py/spire/learner.py](../py/spire/learner.py)：`learner` 记录新增 `"value_std"`；
  - [py/tests/test_health.py](../py/tests/test_health.py)：全界面分类、合并、多角色静默坍缩与宝箱豁免单测。
- **命令行体检**：
  ```bash
  py/.venv/bin/python refactor/eval_run.py --health <run_dir>
  ```
