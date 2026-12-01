# C/1000 三个标准测试集参数搜索

2026-12-01 03:11:06（北京时间）完成，36/36 组、12,336/12,336 次完整视频评测，失败组为 0。每个数据集评测 12 组。完整参数、AUC / PRE / NPR 和历史 B/4000 对照见 [36 组结果 CSV](memory_world_c1000_test_search_20261201.csv)。

| 数据集 | 视频数/组 | C/1000 最高 AUC 的参数组 | C/1000 AUC / PRE / NPR | 历史 B/4000 同参数 AUC / PRE / NPR | AUC 差值（百分点） |
| --- | ---: | --- | --- | --- | ---: |
| OTB99-Lang | 48 | `quality000` | 59.401 / 82.876 / 73.256 | 58.945 / 81.729 / 72.854 | +0.456 |
| LaSOT | 280 | `tau010` | 60.813 / 65.874 / 68.338 | 60.793 / 65.857 / 68.332 | +0.020 |
| TNL2K | 700 | `tau010` | 58.619 / 62.251 / 74.867 | 58.693 / 62.313 / 74.895 | −0.075 |

各指标以百分数记录。差值由未舍入值计算。OTB 上 C/1000 有小幅优势，LaSOT 和 TNL2K 接近父模型。在全部同参数历史对照中，AUC 差值为正的组合分别为 8/12、2/12 和 1/12，三集差值中位数分别为 +0.305、−0.190 和 −0.092 个百分点。本轮结果没有显示 C 阶段训练带来跨数据集的一致增益。

OTB 的 `quality000` 把候选质量重排权重设为 0，同一 C 权重下较历史参考组的 AUC 高 0.194 个百分点。LaSOT 和 TNL2K 的最高 AUC 都出现在 `TAU=0.1`，这组也是历史 B/4000 在两集的最高 AUC 配置。TNL2K 的 `alpha07` 则在 C/1000 的 12 组中取得最高 PRE 和 NPR，分别为 62.276 和 74.899。上述比较属于各自测试集上的有限选参。单个参数的变化也不足以判定模块的训练贡献。

## 运行与评测协议

| 项目 | 记录 |
| --- | --- |
| C 权重 | `output/memory_world_c_b80_b4000_cached_20261127_run02/step_001000.pth.tar`，SHA-256 `e07ec80465ccb6ff7aa74b57485065e6ee3c81622ec65c19b32f20b166aab79a`。1000 步为预定训练终点。 |
| 初始化与训练预算 | 从 B/4000 初始化，两张 GPU、全局 batch 80，1000 步，训练种子 `20261108`。训练记忆读取、世界模型、质量头和未来融合，冻结视觉编码器、语言侧和 CENTER。划分、缓存审计边界及 W&B 核验见 [C 训练记录](MEMORY_WORLD_C_BATCH80_TRAINING_20261127.md)。 |
| 评测代码与配置 | `tracking/sweep_mvlm_generic.py`，Git `c3129d7f85eb26f5051c5c45b6adebb37b1724db`，评测种子 `0`。配置 `experiments/mvlm/mvlm_TF_memory_world_c_b80_cached_20261127.yaml`，SHA-256 `6f3d03086365d692772c68792f6b4feaf7ed75d2d25cb7dddccd5e8a7e16e4d8`。六项推理覆盖值逐组记录在 CSV。 |
| 数据与打分 | OTB99-Lang 48、LaSOT 280、TNL2K 700 条标准测试视频。首帧输出 GT，后续由跟踪器在线输出，计分前转为整数 `xywh`。AUC 取 21 个重叠阈值的成功率平均，PRE 和 NPR 分别取 20 像素和 0.2 归一化阈值。先按视频计分，然后数据集内等权汇总。 |
| 运行资源与完成核验 | 最早一组清单时间为 2026-11-28 12:20:54（北京时间）。运行途中多次按已保存结果续跑。最后一轮用 RTX 3090 的 GPU 3、5、6、7，每卡最多 6 个进程。最终状态与 36 份任务汇总均核实通过。 |
| 历史 B/4000 | 父权重 `output/memory_world_tracker_b_2gpu_b80_20261111_run01/step_004000.pth.tar`，SHA-256 `e43b09b95ec3a2118f2f4734c04a4517ed2dffb0ca70524c4aa710101a33d788`。B 的 LaSOT / TNL2K 存档 Git 为 `dc8bbec6b9723bda43857a9dd0c4f498f9cb2990`，OTB 搜索存档记录入口和配置的源码哈希。 |

## 对照与复现边界

- 36 组 B/C 对照均按六项参数值匹配，并核对了逐视频文件名集合。历史 B 提供总帧数的组也核对了总帧数。CSV 的 `historical_b_variant` 保留历史命名，便于查找名称不同但参数相同的组合。
- 两批评测都采用项目首帧 GT、整数框和逐视频等权指标。历史 B 使用旧入口，本轮用通用入口。坐标处理、逐帧输入与预测等价性没有通过重跑 B 验证，因而把差值作为历史对照。C 的搜索网格不含原始推理参数组合。
- TNL2K 的 `Fight_video_6-Done` 沿用历史评测的空字符串输入。预训练数据是否与标准测试集重叠未逐视频核实。各数据集最高分来自测试集选参，独立泛化需要另行使用固定配置和合适的留出数据核对。
- 服务器证据目录为 `output/memory_world_c1000_test_search_20261128_run01/`。目录内有 `plan.json`、`parallel_status.json`、`LIVE.md`、每组 manifest / status / summary、逐视频预测以及续跑记录。历史 B 指标来自 `output/memory_world_b_otb_historical_params_20261112_run01/`、`output/memory_world_b_otb_sweep_20261112_run01/` 和 `output/memory_world_b_lasot_tnl2k_sweep_20261112_run01/` 的 `manifest.json` 与 `summary.json`。原始运行产物保留在服务器。
