# SpireNet 网络学习优化与渐进验证计划

> **定位**：聚焦**“如何优化神经网络的学习机制”**（MDP 建模、奖励信号、信用分配、探索与表征），暂不分散精力处理版本兼容等纯工程问题。  
> **前置诊断**：见 [find.md](./find.md)（从现有补丁反推的 3 个建模层核心矛盾）。
>
> > [!IMPORTANT]
> > **当前最新正式基线（Active Baseline = `EXP-03` B 组算法基线 + `EXP-04` D2 性能基线）**
> > 后续**所有新实验**必须严格基于以下配置出发，**禁止退回最原始基线**：
> > - **动作空间（`EXP-01` / `EXP-06`）**：`hosts.canonical_rest = true`、`tokenizer.commit_select = false`、`tokenizer.commit_removal = true`、`tokenizer.cycle_ban = true`
> > - **时间尺度（`EXP-02` / `EXP-03`）**：`ppo.gae.macro_micro = true`、`ppo.gae.stitch_segments = false`（已正式淘汰 `stitch_segments=true`）
> > - **Win 4060 性能配置（`EXP-04` D2）**：`2 actors × 12 envs = 24 envs`（正好为 6 角色整数倍）、`iteration_samples = 2048`、`blocking_sync = false`、`cuda_graphs = true`（`~1,015 DPS`）
> > - **多角色混训开关（`EXP-05` 新增，单训默认关、混训全开）**：`episodes.partition_envs`、`ppo.adv_norm_by_lineup`、`ppo.balance_lineup_loss`
> > - **奖励配置（`EXP-09` 升格）**：`rewards.hp_coef = 0.0`（移除血量势能塑形后，Critic 精度、喝药、买遗物、长期熵保持与同算力胜率全面胜出）
> > - **中长线稳定性超参（`EXP-08` 排雷升格，并在 `EXP-08` / `EXP-09` 实战验证）**：`ppo.lr = 2e-4`、`ppo.target_kl = 0.03`（原版 `learner.py` 为省 GPU→CPU 同步默认关闭 `target_kl`，但在本 4 层模型中长线训练中开启后几乎无吞吐损失且能有效兜底防 KL 爆炸；**禁止在 >2,000u 长跑中使用 `lr=1e-3`**）

---

## 一、反补丁与实验管理纪律（每次推进必须遵守）

为了避免走回“不断打补丁、实验编号混乱、基线回退”的老路，所有修改与实验遵循以下规则：

1. **单变量原则**：每次实验只验证 **1 个明确假设**，不把多个改动打包在一起。
2. **强制继承最新基线**：所有新实验配置必须从顶部 **Active Baseline** 派生，并在实验日志开头明确写出所基于的基线版本。
3. **编号与归档规范**：每个实验组按 `EXP-XX` 顺序编号，对应 1 份 `EXP-XX_<topic>.md` 日志与 `expXX_*.json` 配置文件，结束后立即更新下方「实验组记录表」。
4. **体检仪表盘防副作用**：每次跑完不仅看目标指标（`AvgFl`/`TailFl`/`EV`），必须同时记录副作用监控指标（`CycBan%`、`Ent`、`RestH`、`CSelH`、吞吐 `DPS`）并运行 `eval_run.py --health` 检查防坍缩雷达（详见 [HEALTH_OBSERVABILITY.md](./HEALTH_OBSERVABILITY.md)）；多角色混训还必须核对**各角色步数占比**与**分角色坍缩告警**。
5. **可回滚结论**：每个实验结束后必须给出明确结论——`保留并升格为新基线`、`回滚/淘汰` 或 `需上 CUDA 长跑复验`。
6. **远程 Win 后台启动与跨 SSH 二次验活（`EXP-03` / `EXP-08v2` / `EXP-10` 踩坑教训）**：禁止在 Windows OpenSSH 会话内直接用 `Start-Process` 挂后台长跑（SSH 断开时 OpenSSH 会连带杀掉子进程树）。远程启动 Win 长跑**必须**通过 Windows 计划任务（`schtasks`）彻底脱离 SSH 会话，且 **`schtasks /Run` 启动后必须立刻 `schtasks /Delete` 删除任务定义**（防止旧任务半夜自动复发双开抢显存）；**Win 启动脚本严禁裸写 `python`，必须显式调用 `& py\.venv\Scripts\python.exe`**（防止误调系统 CPU PyTorch 导致速度暴跌 17 倍并卡死整机）；启动后另开独立 SSH 复查 `python`/`dotnet` 进程数、**GPU 显存（> 4,000 MiB）与 `metrics.jsonl` 中的 `fast_path=true` / `samples_per_s`**，才算启动成功。

---

## 二、推进路线图

### Phase 0：打通本地最小验证闭环（当前阶段）
- [x] macOS arm64 原生编译并启动 `SpireHost`（`v0.114.0`，词表与 `catalog.json` 导出零差异）
- [x] 跑通 Python ↔ `SpireHost` 联调（`py/scripts/smoke_real_host.py`，单宿主 249 decisions/s，0 错误）
- [x] 跑通 `EXP-000`：Mac（PyTorch MPS + 4 真宿主）小模型短跑基线（40.7s 完成 15 updates / 253 局，0 报错）

### Phase 1：主线 A — 动作空间规范化（治“UI 噪音与信息割裂”）
- **目标问题**：火堆界面把“锻造”拆成 3 步 UI，导致外层看不到升级预览、内层看不到父级选项，且被迫依赖 `commit_select` 扣掉取消键。
- **核心假设**：将火堆的“锻造 + 选牌”折叠为单步原子动作（或在同一决策点补齐升级预览），可以无需 `commit_select` 补丁就消除“反复点取消”病态，并提升网络在火堆上的决策质量。
- **验证方式**：关闭 `commit_select`，对比 `原版多步 UI` vs `原子动作` 的火堆取消率、升牌率、选牌合理性与前期爬塔速度。

### Phase 2：主线 B — 奖励信号与时间尺度解耦（治“短视与信用分配失效”）
- **目标问题**：`hp_shaping` 在 Critic 未收敛前制造回血短视；`floor/elite` 进度奖励诱导苟活；战斗内数百步出牌稀释了战斗外构筑决策的梯度。
- **阶段决策（2026-12-15）**：
  - **暂缓改动 `hp_shaping` 与进度奖励（矛盾 2 挂起）**：
    1. `EXP-002` 引入营火原子动作后，`RestH` 已维持在健康区间（`0.461`），未发生探索锁死；在 19M 长线训练下，势能塑形（`hp_shaping`）会随 Critic 收敛回归理论无偏，贸然删改或破坏势能形式反而可能拖慢战斗学习或引入永久偏差。
    2. `floor/elite` 进度奖励虽在长线存在理论偏差，但在本地 Mac 60u（0% 胜率）阶段无法提供有效验证信号；留待后续上 CUDA 长跑、胜率起飞后再评估衰减或切向 `pwin`。
  - **Phase 2 后续重心**：聚焦不受训练步数自然消除的结构性问题——**矛盾 1（微观战斗 vs 宏观构筑的时间尺度撕裂与信用分配）**，以及继续排查其他高性价比的 **动作空间/表征规范化** 点。
- **验证方式**：在 `EXP-002` 基线上，优先评估时间尺度解耦或新的动作空间规范化改动对长视野决策（升牌、删牌、构筑）与平均层数的影响。

### Phase 3：主线 C — 放开人为拐杖后的自主学习（治“表征与探索上限”）
- **目标问题**：静态删牌表（`removal-ratings.json`）与重度手工规则替代了网络的自主判断。
- **核心假设**：在 Phase 1 & Phase 2 改善学习信号后，即使完全不给静态删牌表，网络也能通过合理的探索机制自主学会区分“废牌/诅咒 vs 核心牌”。
- **阶段结论（`EXP-06`）**：
  - 确认当前基线已默认关闭 `removal_rule`，新增不依赖评分表的纯体检分类器 `RemovalClassifier`（默认记录 `Rem/Ep`、`RemCan%`、`Junk%` 至 `metrics.jsonl` 与 `eval_run.py`）；
  - 通过 `tokenizer.commit_removal = true` 消除战斗外 `DECK_REMOVAL`（商店/事件删牌）的 0 成本 `CANCEL` 自环，`RemCan%` 从 `8.97%` 精准归 `0.00%`，纳入新基线。

### Phase 4：主线 D — 全角色统一表征与跨职业泛化（治“一角一网的样本浪费与跨职业 OOD”）
- **目标问题**：每个角色从头单训一个网络，导致 70%~80% 的通用知识（怪物 AI、格挡/斩杀、地图、商店、通用遗物）重复学习；且单角色网络在局内碰到跨职业卡牌/机制（如棱镜碎片、跨职业事件）时属于 OOD，无法有效应对。
- **核心判断与设计原则**：
  - **机制同源性**：绝大多数职业机制本质上是“伤害/防御/费用循环”的不同数值表达（如毒、力量、易伤、虚弱、充能球底层高度相通，仅愚者等少数强状态机机制较特殊），因此**纯共享骨干本身具备很高的可行性**；
  - **禁止按 `character_id` 做硬隔离分支**，保持全职业在同一个共享语义空间内交互，天然兼容跨职业卡牌/机制融合。
- **推进思路**：
  1. 优先验证最干净的**纯共享骨干多角色联合训练**（`episodes.lineups` 混合采样），在同等总步数下对比“多角色联训” vs “单角色各分 1/N 步数单训”的样本效率与爬塔表现；
  2. 针对多角色混训的工程痛点，优先解决**按角色分池做 Advantage 归一化**与**采样配比均衡**；若实测发现愚者等特殊机制与其他角色存在明显梯度拉扯，再针对性引入**内容/机制驱动的 MoE**（而非按角色 ID 硬路由）。

---

## 三、实验组记录表（Experiment Groups）

| 实验组 | 日期 | 对照组与变量 | 核心结论 | 详细日志 |
| :--- | :--- | :--- | :--- | :--- |
| **`EXP-01`** | 2026-12-15 | **Phase 1 营火动作空间**（A 原版 / B 裸奔 / C 1层原子动作 / D 2层仅禁取消，60u） | 1 层原子动作 + 同场预览显著优于 2 层仅禁取消（`RestH 0.461`、`AvgFl 8.89`）；确立“营火 1 层、商店 2 层”边界。**状态：机制成立，待 19M 长跑复验** | [EXP-01_rest_action_space.md](./EXP-01_rest_action_space.md) |
| **`EXP-02`** | 2026-12-15 | **Phase 2 时间尺度解耦**（Base=`EXP-01` C / A `macro_micro=true` / B `macro_micro+stitch`，60u） | `macro_micro=true` 显著提升 `EV`（`0.109→0.188`）并带动选牌收敛（`CSelH 0.907→0.761`、`MaxFl 22`），**保留为新基线**；`stitch=true` 将 `EV` 推至 `0.343`、`TailFl 10.05` 但 `RestH` 降至 `0.171`，**列入 19M 长跑复验** | [EXP-02_macro_micro_gae.md](./EXP-02_macro_micro_gae.md) |
| **`EXP-03`** | 2026-12-15 | **4 层模型中长线复验**（Win 4060 / 3,000u：A 原版基线 / B `canonical_rest+macro_micro` / C B+`stitch`） | **B 组全面夺冠**：`AvgFl 16.52`（A 组 `6.12`）、`TailFl 18.97`（A 组崩盘至 `2.00`）、进二幕率 `19.45%`（12 倍）、进三幕率 `0.75%`（50 倍）、**打出 2 局通关**（A 组 0、C 组 1）、`EV 0.678`、`CycBan 0.00%`；**正式确立 B 组为新基线，淘汰 `stitch_segments=true`** | [EXP-03_win_4layer_3000u.md](./EXP-03_win_4layer_3000u.md) |
| **`EXP-04`** | 2026-12-15 | **Win 4060 性能与吞吐压测**（Actor 并发 `1~4` × `blocking_sync` × `cuda_graphs`，20u 稳态） | **`D2`（`2a×12e, iter=2048, blocking_sync=false, cuda_graphs=true`）锁定本机最优**：解除 Learner 限流（`Thr 0.48→0.00`），稳态吞吐从 `374` 提至 **`1,014.9 DPS`（2.71x）**，显存 `5.38 GB / 8 GB`；20M 步约 `5.5~6.2h`，50M 步约 `13.7~15.5h` | [EXP-04_win_perf_tuning.md](./EXP-04_win_perf_tuning.md) |
| **`EXP-05`** | 2026-12-15 | **Phase 4 六角色混训 vs 单训**（Win 4060 / 4 层模型 / 等算力 `3.07M` 步：单训 `6×250u` vs 混训 `1×1500u`，启用 `partition_envs + adv_norm_by_lineup + balance_lineup_loss`） | **正式对照 6:0 全胜**：6 角色步数占比锁死 `16.5%~16.8%`，`AvgFl` `10.80→12.48`（`+1.67/+15.5%`），`TailFl` `12.36→14.37`（`+2.01`），**进二幕率均值翻 2.75 倍**（`DEFECT` `17.25%`/冲至 50 层、`SILENT` `4.75x`、`FOOL` `2.24x`），`EV 0.392`、`CycBan 0.00%`。**正式确立为 Phase 4 混训标准基线** | [EXP-05_win_multichar_vs_solo.md](./EXP-05_win_multichar_vs_solo.md) |
| **`EXP-06`** | 2026-12-15 | **Phase 3 自主删牌体检 + 消除删牌取消自环**（Mac 60u：基线 vs `tokenizer.commit_removal=true`，无静态删牌表） | 新增无评分表依赖的 `RemovalClassifier` 体检指标；开启 `commit_removal=true` 后 **`RemCan%` 从 `8.97% → 0.00%`**，`CycBan% 0.56%→0.33%`，`AvgFl 9.04→9.90`，`TailFl 10.10→11.61`，`EV 0.304→0.534`。**保留并升格为新基线** | [exp06_canonical_removal_60u.json](./exp06_canonical_removal_60u.json) |
| **`EXP-07`** | 2026-12-15 | **直训 A10 vs A0 摸底对照**（Win 4060 / 4 层模型 / 6 角色全混训 `1,500u` / `3.07M` 步；与 `EXP-05` 严格单变量对照，仅改 `ascensions=[[10, 1.0]]`） | **实锤直训 A10 冷启动极吃力**：`AvgFl 8.66`（A0 `12.48`）、`TailFl 9.12`（后半段近乎停滞）、进二幕率均值仅 `4.27%`（95.7% 死在 1 幕，0 接触 3 幕）、**Critic `EV` 仅 `0.011`**（A0 `0.392`）且熵已掉至 `0.64`。**正式否定直训 A10，确立 `A0 → ... → A10` 稳步阶梯推进路线** | [exp07_win_multichar_a10_1500u.json](./exp07_win_multichar_a10_1500u.json) |
| **`EXP-08`** | 2026-12-16 | **6 角色全基线 `A0 → A10` 长跑摸底**（Win 4060 / 4 层模型 / `10,000u` / `20.5M` 步，`lr=2e-4, target_kl=0.03` + `commit_removal=true` + `ascension_curriculum`） | **全程零崩盘完成（100%）**：`EV=0.840`、`KL=0.0053`、`DPS=2,546`，累计 `102,901` 局打出 **`11` 局通关**（`DEFECT 9`、`IRONCLAD 2`），尾段 5/6 角色均层破 20 并摸到 48 层（`DEFECT AvgFl 29.02 / Act2 96.7%`），未达 10% 胜率升 A1 门槛。体检精准暴露 3 个长线瓶颈（`Ent=0.18` 偏低）：**① 死时揣 `2.66` 瓶药水但 `use_potion=0%`；② 5 角色 `CARD_REWARD` 锁死 `pick 97%~100%`；③ `REST` 几乎 `0%` 锻造（92% 回血）** | [exp08v2_win_multichar_a0_to_a10_10000u.json](./exp08v2_win_multichar_a0_to_a10_10000u.json) |
| **`EXP-09`** | 2026-12-16 | **去除血量势能塑形长跑对照**（Win 4060 / 4 层模型 / `25,000u` / `51.2M` 步；与 `EXP-08` 严格单变量对照，仅设 `rewards.hp_coef = 0.0`） | **全面胜出，正式升格进 Active Baseline**：10,000u 同算力节点 **`18` 胜**（`EXP-08` 为 `11` 胜，**+64%**）；25,000u 累计 `277,375` 局打出 **`106` 胜且 6 角色全员通关**（`DEFECT 53 / REGENT 23 / IRONCLAD 18 / NECRO 5 / SILENT 4 / FOOL 3`），尾段全员均层破 20（`DEFECT AvgFl 30.24 / Act3 20.0%`）；`EV=0.862`、`COMBAT EV=0.900`、`Ent=0.41`、`KL=0.0029`；药水使用起飞（`use_potion 0%→2%`、`DeathPot 2.66→1.11`）、商店 `buy_relic 1%→9%`。同时证实 `REST` 0% 锻造与 `CARD_REWARD` 100% 拿牌并非 `hp_shaping` 所致，留待后续单变量攻关 | [exp09_win_multichar_no_hp_shaping_25000u.json](./exp09_win_multichar_no_hp_shaping_25000u.json) |
| **`EXP-10`** | 2026-12-16 | **宏观 Top-1 反遮罩 × 双派奖励分化 2×2 短跑对照**（Win 4060 / 4 层模型 / 6 角色 `500u`：A 基线 / B 双派去 `floor/elite` / C 宏观 Top-1 反遮罩 `p=0.2` / D B+C） | **验证 Top-1 反遮罩有效打破 `REST` 锁死，且暴露简单清零 `floor/elite` 的双派设计过浅**：A 组 `500u` 照例锁死（`REST smith 0.0%, REST_H 0.005, TailFl 16.66`）；**C 组（纯 Top-1 遮罩）**将 `REST smith` 拉至 **`10.6%`**（`REST_H 0.633`）且基本保住爬层（`AvgFl 12.34, MaxFl 48`）；**D 组（B+C）**`REST smith` 达 **`18.8%`**、`EV=0.841` 全场最高，但 B/D 组因 B 派清零 `floor/elite` 后 500u 几乎无正反馈导致前期爬层偏慢（`TailFl 13.02 / 10.97`）；4 组 `CR pick` 仍为 `99.2%~100%`。**结论：保留宏观 Top-1 反遮罩，下一阶段将双派升级为基于 5 种底层资源估值向量 $w$ 的多目标流派（`EXP-11`）** | [exp10_A_baseline_500u.json](./exp10_A_baseline_500u.json) |
| **`EXP-11`** | 2026-12-16 | **5 资源偏好向量 MORL + 宏观 Top-1 反遮罩 `p=0.2`**（Win 4060 / 4 层模型 / 6 角色 `500u`，7 种资源偏好在 24 宿主内按局确定性轮转，`resource_pref_scale=1.0`） | **成功撬动全部长期锁死的宏观决策，并首次打破 `CARD_REWARD` 100% 拿牌**：`REST smith` 提至 **`15%`**（`REST_H 0.635`，0 坍缩）、`CR pick` 首次降至 **`96.9%`**（`CR_H 0.531`）、`Rem/Ep` 提至 `0.252`、商店分化为 `buy_potion 40% / buy_card 10% / buy_relic 7%`；`EV=0.749`、`Ent=0.64` 较 `EXP-10 C`（`0.640 / 0.31`）显著回升。但短跑爬层略落后于 A/C（`AvgFl 11.51, TailFl 13.77, Act2 2.2%`），原因在于 `resource_pref_scale=1.0` 偏强导致 `KL=0.0201 / Clip=0.143` 偏高，且 Top-1 遮罩误伤 `TREASURE`（`skip 16.4%`）。**结论：排除 `TREASURE` 误伤，下一步优化偏好权重/自适应缩放机制** | [exp11_resource_morl_top1_500u.json](./exp11_resource_morl_top1_500u.json) |
| **`EXP-12`** | 2026-12-16 | **完整版 PopArt 双头向量 Critic + 双路独立 GAE + 量纲无关优势融合 + 排除 `TREASURE`**（Win 4060 / 4 层模型 / 6 角色 `500u`，`pref_value_head=true, pref_adv_coef=0.2`） | **全场首次达成 `[OK]` 零告警，彻底治好 `EXP-11` 副作用**：`KL` 从 `0.0201 → 0.0059`、`Clip` 从 `0.143 → 0.041`；`TREASURE skip` 归 `0%`；`TailFl 15.37`、`Act2 4.5%`、`MaxFl 48`（触及 3 幕）全面反超纯遮罩 `EXP-10 C`；`EV=0.769`（`CARD_REWARD EV=0.686` 全场最高）、`REST smith 13%`（`REST_H 0.618`）、`use_potion 2%`。**结论：架构干净稳定，进入 `EXP-13`（4,000u / ~1h）中长跑复验** | [exp12_popart_vector_critic_500u.json](./exp12_popart_vector_critic_500u.json) |

| **`EXP-13`** | 2026-12-16 | **PopArt 向量 Critic + 双路独立 GAE 中长跑复验**（Win 4060 / 4 层模型 / 6 角色 `4,000u` / `50,105` 局，与 `EXP-12` 严格同配置，仅拉长至 4,000u / ~58 分钟） | **4,000u 全程 `[OK]` 零告警，全面验证架构中长线稳定性**：`AvgFl 16.48`、`TailFl 18.76`、`P50=17.0`、`P90=25.0`、`Act2 18.6%`、`Act3 0.4%`、`MaxFl 50`、`DeathPot 0.32`；`EV=0.841`（`COMBAT 0.886 / EVENT 0.821 / CR 0.776 / SHOP 0.736`）、`KL=0.00337`、`Ent=0.36`；`REST smith` 稳定保持 **`9%`**（`REST_H 0.565`）、`TREASURE skip 0%`。唯一残留：`CARD_REWARD pick` 仍为 `100.0%`（薄牌流派线性 `-deck_count` 与主线冲突且占比仅 1/7）。**结论：PopArt 双头向量 Critic + 双路 GAE + 排除宝箱反遮罩验证成功，后续重点讨论 `CARD_REWARD` 跳牌探索与牌库构筑信号** | [exp13_popart_morl_4000u.json](./exp13_popart_morl_4000u.json) |

| **`EXP-14`** | 2026-12-16 | **普通战 / 精英战净战损优势，编号已占用**（继承 EXP-13，A/B 各 `500u`，仅比较 `ppo.combat_hp_loss_adv_coef=0.0 / 0.1`） | **500u 双组完成，维持原基线。** B 组均层 11.84→12.04，但尾段均层 14.87→14.25、进二幕率 3.5%→2.9%。后 250u 普通战与精英战的训练样本战损均未下降。固定进战状态的配对验证待做。 | [EXP-14 实验设计](./EXP-14_combat_hp_loss.md) |
| **`EXP-15`** | 2026-12-16 | **归档的纯外在对照**（Actor 使用 8 档条件输入和 UCB，共享内存未传输分档折扣和 RND 字段，Learner 使用默认外在折扣） | `EV=0.837`、`Ent=0.49`、`RestH=0.019`、`Junk%=43.0%`、`DPS=2467`、`TailFl=13.79`（尾 600 局 `14.03`，SILENT `13.92` 对照 EXP-14-A `13.78`）。完整版由 EXP-16 单独验活。 | [exp15_agent57_500u.json](./exp15_agent57_500u.json) |
| **`EXP-16`** | 2026-12-16 | **完整 Agent57-PPO（500u 验活）**（修齐 ShmRing 传输、RND $s_{t+1}$ + 二阶矩 RMS 缩放 + checkpoint 恢复、优势融合与角色均衡解耦、角色 EMA 去基线 UCB `ucb_beta=0.15`；同种子 `20261216`，6 角色 A0） | **500u `[OK]` 机制全面验活，结构指标四组第一。** `EV=0.886`（战斗 EV `0.941`）、`Junk%=49.0%`（+13.2pp vs 14-A）、`CycBan%=0.09%`、`DPS=2557.8`、`MaxFl=46`；`Ent=0.81`、`RestH=0.057`（28.5× vs 14-A）、`CSelH=0.797`。RND 误差平滑下降 87%（`0.0400→0.0052`），触顶率 `0%`，内在/外在优势比稳在 `0.19`；UCB 末 2,000 局已向纯冲分档 0 倾斜（占比 `14.8%`，均层 `13.08` 最高；高探索档 7 降至 `10.8% / 12.10`）。因 500u 仍在广探索期，混合 `TailFl=12.35`（`AvgFl=10.54`）；末次 `KL=0.0270 / Clip=0.1728`，后续中长跑需配合 `cosine` LR 退火。 | [exp16_agent57_500u.json](./exp16_agent57_500u.json) |
| **`EXP-17`** | 2026-12-17 | **完整 Agent57-PPO 中长跑对照**（Win 4060 / 4 层模型 / 6 角色 A0 `4,000u` / `52,665` 局；与 `EXP-16` 严格同配置，仅拉长至 `4,000u`，主对照 `EXP-13`） | **4,000u 全面落后于 `EXP-13` 且触发 4 个战斗坍缩告警，定位到 2 个实现 Bug。** `AvgFl 14.20`（`EXP-13` `16.48`）、`TailFl 16.21`（`18.76`）、`P90=17.0`（`25.0`）、`Act2 7.9%`（`18.6%`）、`EV=0.790`（`0.841`）、`Ent=0.21`（战斗 `NormH=0.141` 坍缩至 `play_card 95.6% / use_potion 0%`），仅 `REST smith 12%` 略高。代码级排查确认根因：① `learner.py` 对 `pref_advantages` 做了 `adv_norm=True`，把已衰减 97.6% 的 RND 残余误差强行拉回单位方差，造成永久 `~19.5%` 噪声；② 宏观 RND 噪声被灌入占 74% 的战斗微观步，引发中段 `early_stop` 高达 `30%` 并诱发战斗坍缩。**结论：修掉上述 2 个 Bug 并缩减至 4 档 $(\gamma,\beta)$ 后复验（`EXP-18`）** | [exp17_agent57_4000u.json](./exp17_agent57_4000u.json) |
| **`EXP-18`** | 2026-12-17 | **修复版 4 档 Agent57-PPO（1,000u 验活 → 4,000u → 25,000u 通宵长跑）**（去掉内在优势 `adv_norm=True` 改仅去均值、RND 彻底隔离战斗微观步、`n_policies=4`；同种子 `20261216`，6 角色 A0，25,000u 终极对照 `EXP-09`） | **25,000u 全程 `[OK]` 0 告警，绝地反超 `EXP-09` 且历史上首次同时打通跳牌/锻造/药水三大长线死结，正式升格为新基线！** 前 10,000u 慢热仅 2 胜，后 15,000u 狂砍 105 胜，累计 `287,787` 局打出 **`107` 胜（反超 `EXP-09` 106 胜）且 6 角色全员通关**（`IRONCLAD 41 / DEFECT 35 / REGENT 17 / NECROBINDER 7 / FOOL 6 / SILENT 1`）；`AvgFl 19.70`、`TailFl 22.61`、`P90=33.0`、`Act2 32.9%`、`Act3 3.0%`、`EV=0.843`（`SHOP 0.936 / CARD_SELECT 0.928 / COMBAT 0.860`）。行为实现历史性突破：**`CARD_REWARD` 自然涌现 `21%` 跳牌**（`pick 79% / NormH 0.439`）、**`REST smith 10%`**（`NormH 0.526`）、**`SHOP buy_relic 10%`**、**`DeathPot` 压至 `0.04` 瓶**（`EXP-09` 为 `1.11`）；末 10,000 局 UCB 教科书级收敛至纯冲分长视野档 `p=0`（占比最高 `28.3%`，`AvgFl 23.03 / Act2 50.2% / Act3 6.3%`）。 | [exp18_agent57_fix_1000u.json](./exp18_agent57_fix_1000u.json) |
