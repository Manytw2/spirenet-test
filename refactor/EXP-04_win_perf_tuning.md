# EXP-04：Windows RTX 4060 吞吐与性能配置压测

- **日期**：2026-12-15
- **硬件环境**：Windows 11 + RTX 4060 Laptop GPU (8 GB VRAM) + Intel Core i7-14700HX（20 核 / 28 线程）+ 31.8 GB RAM
- **测试基线**：`EXP-03-B`（4 层 Transformer `d_model=256, n_layers=4, n_heads=4, d_ff=512`，`IRONCLAD` A0，`canonical_rest=true`, `macro_micro=true`, `stitch=false`）
- **压测方式**：每组固定运行 `max_updates=20`（`iteration_samples=2048`，约 4.1 万步），统计 `updates 5~20` 的稳态 `DPS`（decisions/s）、Learner 限流率（`throttled_frac`）、`batch_mean` 与 GPU 监控指标。

---

## 一、压测背景与瓶颈诊断

在 `EXP-03-B`（`1 Actor × 12 env`，`iteration_samples=1024`，`cuda_graphs=false`，`blocking_sync=true`）中：
- 全程平均吞吐仅 **`374.0 DPS`**（334 万步耗时 1 小时 50 分钟）；
- 全程 436 条 GPU 监控显示：GPU 平均利用率仅 **`32.3%`**（峰值 `91.0%`），平均功耗 **`19.2W`**（峰值 `63.8W`），显存 **`4,645 MB`**；
- 性能拆解显示单进程 Python Actor 每步 CPU 开销达 `1,961 µs`（其中 `encode` 占 `883 µs`），GPU 推理仅 `263 µs`，20 核 CPU 与 4060 GPU 均处于明显欠饱和状态。

---

## 二、分步压测结果

### 1. Actor / 宿主并发扩展（`cuda_graphs=false, blocking_sync=true`）

| 对照组 | 配置 | 总宿主 | 稳态 `DPS` | `batch_mean` | `Thr`（限流率） | GPU 均值 | 显存峰值 | 功耗均值 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EXP-03-B`（原基线）** | `1a × 12e, iter=1024` | 12 | `374.0` | 5.9 | `0.16` | 32.3% | 4,645 MB | 19.2W |
| **`C1`** | `2a × 12e, iter=2048` | 24 | `549.8` | 9.5 | **`0.47`** | 21.9% | 4,709 MB | 17.0W |
| **`C2`** | `3a × 12e, iter=2048` | 36 | `494.0` | 7.0 | **`0.44`** | 6.3% | 2,443 MB | 5.7W |
| **`C3`** | `4a × 10e, iter=2048` | 40 | `505.5` | 6.4 | **`0.46`** | 28.0% | 6,626 MB | 17.2W |

**诊断**：扩到 2 Actor 后，吞吐刚到 `550 DPS` 就撞上横线，`3/4 Actor` 反而略降，且三组 `throttled_frac` 全部卡在 **`0.44 ~ 0.47`**——说明瓶颈已经从 Actor 转移到了 **Learner 侧的同步/调度开销**。

---

### 2. 解锁 Learner 瓶颈（`blocking_sync=false` 与 `cuda_graphs=true`）

| 对照组 | 配置 | 总宿主 | 稳态 `DPS` | 相对基线 | `batch_mean` | `Thr`（限流率） | GPU 均值 | 显存峰值 | 功耗均值 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D1`** | `2a × 12e, blocking=false, cg=false` | 24 | `530.0` | 1.42x | 8.6 | `0.48` | 20.0% | 4,751 MB | 16.9W |
| **`D2`（最优 🏆）** | **`2a × 12e, blocking=false, cg=true`** | **24** | **`1,014.9`** | **2.71x** | **8.1** | **`0.00`** | **19.0%** | **5,376 MB** | **18.2W** |
| **`D3`** | `3a × 10e, blocking=false, cg=true` | 30 | `947.7` | 2.53x | 4.7 | `0.00` | 22.2% | 6,267 MB | 18.6W |

---

## 三、核心结论与推荐硬件配置

1. **真正卡死 Learner 的元凶是 `learner.cuda_graphs=false`**：
   - 单独关闭 `blocking_sync` 无效（`D1` 仍为 `530 DPS`、`Thr=0.48`）；
   - 开启 `learner.cuda_graphs=true` 后，Learner 限流率直接从 `0.48` 归零至 **`0.00`**，稳态吞吐跃升至 **`1,014.9 DPS`**（相对 `EXP-03-B` 提速 **2.71 倍**）。
2. **本机最优甜蜜点锁定为 `D2`**：
   - `actor.actors = 2`
   - `hosts.envs_per_actor = 12`（总计 24 个 `SpireHost`）
   - `learner.iteration_samples = 2048`（`ring_capacity_samples = 16384`）
   - `learner.blocking_sync = false`
   - `learner.cuda_graphs = true`
   - 显存峰值 **`5,376 MB / 8,188 MB`**，留有约 2.8 GB 安全余量；继续增至 `3 Actor × 10 env`（`D3`）会因 30 个 `.NET` 宿主抢占 CPU 核/缓存导致 `batch_mean` 跌至 `4.7`、吞吐反降至 `947.7 DPS` 且显存涨至 `6,267 MB`。
3. **大规模训练耗时预估（按 `D2` 实测 `900 ~ 1,015 DPS`，已计入中后期对局变长的约 10% 衰减）**：
   - **20M 步**：**~5.5 – 6.2 小时**（原配置需 ~14.9 小时）
   - **50M 步**：**~13.7 – 15.5 小时**（原配置需 ~37.1 小时）
4. **空闲 GPU 算力的进一步利用方向**：
   - `D2` 下 `Thr=0.00` 且 GPU 均值仅 `19%`，后续长跑可在几乎不损失 `DPS` 的前提下，将 `ppo.epochs` 从 `1` 提升至 `2`（提高样本复用率/UTD）或适度扩大模型容量（如 6 层）。
