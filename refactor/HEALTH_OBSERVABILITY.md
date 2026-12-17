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

## 二、构筑感知探针体检（Deckbuilding & Representation Probes）

> **定位**：上面的 `HealthStats` 只能看出策略“活没活着、有没有死锁”（例如 `CARD_REWARD` 出现 21% 跳牌），但无法区分模型是在**背静态单卡强度表 / 按层数机械跳牌**，还是真正学会了**上下文相关的卡牌构筑选择**。  
> **原则**：**完全只读（`torch.inference_mode()` + 保持 `model.training` 状态不变）、离线旁路运行、零人工流派先验、与牌组张数无关**，不向训练注入任何额外 reward 或 loss。

| 探针维度 | 核心检测问题 | 核心指标与防误判机制 |
| :--- | :--- | :--- |
| **Probe 1：反事实换牌组（Counterfactual Deck Swap）** | 选牌时看没看当前牌组？还是在背静态强卡表？ | 固定 `CARD_REWARD` 候选牌与血量/层数/金币，**严格跨局**互换同职业同幕的 `Zone.DECK`（及可选 `ItemZone.OWNED` 遗物），同步重映射动作与 `VARS` 指针。输出 **Top-1 翻转率（Flip Rate）**、**JS 散度**、**`\|dV\|`**；并单列**高置信翻转率**（`OrigNormH < 0.5`，防乱选假阳性）与**精确同牌数翻转率**（防只看牌数假阳性）。 |
| **Probe 2：特征消融（Mask Deck / Mask Relics）** | 在选牌/商店/营火中对牌组和遗物的总依赖度各是多少？ | 在 `CARD_REWARD` / `SHOP` / `REST` 界面分别屏蔽 `Zone.DECK` 或 `ItemZone.OWNED`，对比策略 Flip Rate、JS 散度与 `\|dV\|`，拆解模型对牌组 vs. 遗物的依赖权重。 |
| **Probe 3：无先验牌组协同与多样性（PMI + Diversity）** | 整局打下来有没有涌现牌对协同？有没有坍缩成单一套路？ | 仅纳入自然终局（单列截断/中止/溢出局），计算同职业高层局最终牌组的 **两两平均 Jaccard 距离**、**牌组矩阵 SVD 有效秩（Effective Rank）**，以及**完整 2×2 Laplace 平滑 PMI**（正向关联要求观测共现支持，输出正/负共现关联榜）。 |
| **Probe 4：网络表征与 Attention 审计（白盒查病因）** | 网络结构本身到底“看见”牌组了吗？编码层有没有塌缩？ | 直接从 `batch["dest"]` / `types` / `raw` 精准分类 `GLOBAL_SEAT` / `DECK` / `RELIC` / `CANDIDATE` / `OTHER`，Hook 最后一层 `qkv` 与 `mask`（关闭 autocast 以 FP32 复算，兼容 BF16），输出各桶 **Attention 份额与 Token 份额**，以及 `DECK` 池化表征的 **有效秩** 与 **平均余弦相似度**。 |

---

## 三、代码接入点与使用方式

### 1. 在线防坍缩体检（`HealthStats`）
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

### 2. 离线构筑感知探针（`Deckbuilding Probe`）
- **核心模块**：
  - [py/spire/deck_probe.py](../py/spire/deck_probe.py)：4 维度只读探针核心实现、二进制帧重打包与跨表引用重映射；
  - [refactor/probe_deck.py](../refactor/probe_deck.py)：独立 CLI 采样与探针执行入口（自动接通 `Agent57`、`PublicHistory`、`CycleBan`、增量帧 `resolve_elided` 与 `--canonical-rest`）；
  - [py/tests/test_deck_probe.py](../py/tests/test_deck_probe.py)：13 项回归与端到端测试（含自身交换 `logits`/`value` 一致性、trailer 偏移、BF16 Attention 与 CLI smoke test）。
- **命令行体检**：
  ```bash
  # 对训练 checkpoint 运行完整 4 维度构筑探针（Agent57 冲分档 p=0）
  py/.venv/bin/python refactor/probe_deck.py \
      --checkpoint <run_dir_or_ckpt.pt> \
      --policy-index 0 \
      --episodes-per-char 10 \
      --canonical-rest \
      --out <run_dir>/deck_probe.json
  ```
