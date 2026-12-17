# SpireNet 网络学习优化与渐进验证计划

> **定位**：聚焦**“如何优化神经网络的学习机制”**（MDP 建模、奖励信号、信用分配、探索与表征），暂不分散精力处理版本兼容等纯工程问题。  
> **前置诊断**：见 [find.md](./find.md)（从现有补丁反推的 3 个建模层核心矛盾）。
>
> > [!IMPORTANT]
> > **当前最新正式基线（Active Baseline = `EXP-19` 宏观整局 V-trace + `EXP-18` 4 档 Agent57-PPO + `EXP-04` D2 性能基线）**
> > 后续**所有新实验**必须严格基于以下配置出发，**禁止退回旧基线**：
> > - **动作空间（`EXP-01` / `EXP-06`）**：`hosts.canonical_rest = true`、`tokenizer.commit_select = false`、`tokenizer.commit_removal = true`、`tokenizer.cycle_ban = true`
> > - **时间尺度与价值架构（`EXP-02` / `EXP-03` / `EXP-12` / `EXP-19` 升格）**：`ppo.gae.macro_micro = true`、`ppo.gae.stitch_segments = false`、`ppo.gae.macro_vtrace = true`（Learner 侧快慢双轨 + 整局无截断双路 V-trace + CUDA 快路径）、`model.pref_value_head = true`（PopArt 双头向量 Critic + 双路独立 GAE/V-trace）
> > - **探索与多视野学习（`EXP-10` / `EXP-16` / `EXP-18` 升格）**：`ppo.macro_top1_mask_prob = 0.2`（排除 `TREASURE`）、`ppo.agent57.enabled = true`（`n_policies = 4`、`gamma = 0.97~0.999`、`beta_max = 0.3`、仅宏观步 RND 好奇心、内在优势仅去均值不做单位方差拉满、角色 EMA 去基线 UCB）
> > - **奖励配置（`EXP-09` 升格）**：`rewards.hp_coef = 0.0`、`ppo.combat_hp_loss_adv_coef = 0.0`（纯主线外在奖励，零手工资源偏置；战后血量通过模型内置 `hp_pred` 辅助头监督）
> > - **Win 4060 性能与稳定性配置（`EXP-04` D2 / `EXP-08`）**：`2 actors × 12 envs = 24 envs`、`iteration_samples = 2048`、`blocking_sync = false`、`cuda_graphs = true`、`ppo.lr = 2e-4`、`ppo.target_kl = 0.03`、`ppo.ent_coef = 0.006`（**禁止在 >2,000u 长跑中使用 `lr=1e-3`**）
> > - **多角色混训开关（`EXP-05` 升格）**：`episodes.partition_envs = true`、`ppo.adv_norm_by_lineup = true`、`ppo.balance_lineup_loss = true`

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

### Phase 0–4：基础设施、动作规范化、纯主线奖励与六角色联训（✅ 已全部完成）
- [x] **Phase 0（闭环与吞吐）**：macOS/Windows 真宿主联调、`EXP-04` D2 性能基线锁定（`2a×12e, cuda_graphs=true`，稳态 `2,200~2,550 DPS`）与 `eval_run.py --health` 防坍缩体检体系。
- [x] **Phase 1（动作空间规范化）**：`EXP-01` 营火 1 层原子动作（`canonical_rest=true`）+ `EXP-06` 消除删牌取消自环（`commit_removal=true`，`RemCan%` 归 `0.00%`）。
- [x] **Phase 2（时间尺度解耦与纯主线奖励）**：`EXP-02/03` 确立 `macro_micro=true`（淘汰 `stitch_segments`）；`EXP-08/09` 确立 `lr=2e-4, target_kl=0.03` 并移除血量势能塑形（`hp_coef=0.0`），25,000u 达成 6 角色全员通关（106 胜）。
- [x] **Phase 3–4（无静态表自主删牌与六角色共享骨干混训）**：`EXP-05/06/07` 验证纯共享骨干 6 角色混训 6:0 完胜单训，确立 `A0 → ... → A10` 阶梯推进路线。

### Phase 5：无人工偏见的自主探索与多视野学习（✅ 已完成，确立 `EXP-18` 新基线）
- **攻克目标**：解决 `EXP-08/09` 暴露的三大长线死结——`CARD_REWARD` 锁死 100% 拿牌、`REST` 0% 锻造、以及死时残留大量药水。
- **演进路径**：`EXP-10`（宏观 Top-1 反遮罩）→ `EXP-11/12/13`（PopArt 双头向量 Critic + 双路独立 GAE）→ `EXP-15/16/17/18`（完整 4 档 Agent57-PPO：仅宏观步 RND 好奇心 + 去 `adv_norm` 衰减融合 + 角色 EMA 去基线 UCB）。
- **里程碑成果（`EXP-18` 25,000u）**：全程 `[OK]` 0 告警，以 **`107` 胜（6/6 角色全通关）反超 `EXP-09`**，并历史上首次自然涌现 **`21%` 跳牌、`10%` 营火锻造、`10%` 买遗物、`DeathPot = 0.04` 瓶**，UCB 末段精准收敛至纯冲分长视野档 `p=0`。

### Phase 6：整局信用分配、牌组表征与高难度阶梯（当前阶段）
- [x] **宏观整局信用分配（`EXP-19` 已升格为新基线）**：Learner 侧快慢双轨 + 宏观整局双路 V-trace（`macro_vtrace=true`）+ CUDA `SampleBlock`/Graph 快路径，彻底消除 128 步宏观截断；500u 同节点零吞吐损耗（`2,625.6 DPS`）且全面领先 `EXP-18`（`TailFl +1.18`、`Act2 4×`、`CycBan% 降 25×`），同步建立 `probe_deck.py` 四维牌组探针体检体系。
- [ ] **方向 A（长跑复验与难度阶梯）**：基于 `EXP-19` 新基线推进 4,000u / 25,000u 长跑复验（重点对比通关胜率与 `probe_deck.py` 牌组协同 `Flip% / EffRank`），随后推进 `A0 → A1 → ... → A10` 进阶课程并拉升 `SILENT` 等弱势职业胜率。
- [ ] **方向 B（Agent57 精细化）**：针对多 $\gamma$ 单头拟合导致前期慢热的问题，评估按档分头/分档 PopArt 或更优的 $\gamma$ 区间。
- [ ] **方向 C（模型容量与牌组表征升级）**：结合 `probe_deck.py` 诊断，在当前干净的 L1/L2/L3 底座上验证更大模型深度/宽度或牌组强度辅助任务对高难度通关率的天花板提升。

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
| **`EXP-19`** | 2026-12-17 | **Learner 侧快慢双轨 + 宏观整局 V-trace（500u 单变量对照 + 四维牌组探针）**（严格继承 `EXP-18`，仅开启 `ppo.gae.macro_vtrace=true`：微观战斗步走 128 步快轨 PPO，宏观步跨 Segment 整局组装走双路 V-trace + CUDA `SampleBlock`/Graph 快路径；同种子 `20261216`，Win 4060 6 角色 A0 `500u`） | **500u 全程 `[OK]` 0 告警，零吞吐损耗且全指标大幅领先 `EXP-18` 同节点，正式升格进 Active Baseline！** `DPS=2,625.6`（反超 `EXP-18` `2,536.4`，`+3.5%`）、`AvgFl 10.34`（`10.11`）、`TailFl 12.54`（`11.36`，**`+1.18` 层**）、`MaxFl 42`（`33`，**`+9` 层**）、**进二幕率 `1.3%`**（`0.33%`，**4 倍**）、`EV=0.858`（`0.819`）、`CycBan% 0.15%`（`3.84%`，**降 25 倍**）、`DeathPot 0.07`（`0.33`）、`REST smith 15%`（`NormH 0.642`）、`CARD_REWARD NormH 0.676`（无坍缩）。同步完成 `probe_deck.py` 500u 基线快照存档（`policy=0` 贪婪均层 `13.3~18.1`、`MaskDeck |dV|≈0.011`、`Flip=2.0%`、`Deck EffRank=3.62`），待 4,000u/25,000u 长跑复验。 | [exp19_macro_vtrace_500u.json](./exp19_macro_vtrace_500u.json) |
