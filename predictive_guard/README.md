# 双模型预测与逐步安全分析

## 当前 Panda 学习分支（2026-11-22）

目前主训练入口为 `markov_experiment.py`，复用 `workbench_*.py` 的清洁采集、已知机器人几何与监督检查。完整 v5 数据集和重训已完成，但掉落预测未达标；新协议继续修复，具体证据见[马尔可夫修复记录](../docs/MARKOV_REPAIR_20261122.md)。旧 v3/v4 相机监督存在 MSAA 分类编号污染，保留作历史。

- `markov_fast_observation.py`：最近四个已送达 RGB-D 帧与原查询外观构成度量特征，未来未送达帧不能参与。
- `markov_models.py`：状态后验、系统控制器记忆、两个耦合未来转移；支持观测支撑与局部刚体变换。可选接触几何分支仍待训练评价。
- `markov_patches.py` / `markov_support.py`：从观测生成局部表面片与支撑平面；不读真物体 ID 或桌面高度。
- `markov_experiment.py`：缓存审计、按源家族训练/验证、固定运动到停止队列评价及带优化器/随机状态恢复。
- `visual_contact.py`：本地 CLIP 与仿真训练的小型属性头，输出材质和质量先验，不能测量真实质量。
- `markov_runtime.py` / `markov_replay.py`：传感器记录到预测/图像接触证据的接口。完整记录回放已暴露自表面混淆和耗时问题，当前不具备安全放行资格，也不代表闭环成功。

- `workbench_data.py`：版本化 RGB-D、LiDAR、关节观测和候选剩余动作；离线监督与输入分离。
- `workbench_simulation.py` / `workbench_readiness.py`：robosuite Panda 传感器采集、动作签发时间和标签审计。
- `workbench_training_audit.py`：训练侧材料点独立表面检查、关闭 MSAA 重渲染及位置/速度标签核对；真值只用于离线审计。
- `workbench_models.py` / `workbench_interactions.py`：两小模型、图像编码、历史表面软匹配和动态交互图，输出当前估计及未来几何/速度。
- `workbench_learning.py`：按源场景家族隔离训练与验证，保存权重、曲线、来源与选择依据。
- `workbench_interaction_experiment.py` / `workbench_interaction_audit.py`：v4 冻结采集划分与独立历史点来源核查。
- `workbench_latency.py` / `workbench_interaction_report.py`：单动作块计时与验证汇总。
- `workbench_preflight.py`：完整清洁数据、同源物理过程、信息隔离和训练梯度的训练前检查；`workbench_surface_export.py` 从固定机器人描述导出表面几何。

Panda 的完整安全前缀、扫掠几何、接触后果判定、在线参数适配和 π0.5 闭环尚未完成；下方历史原型已实现的接口不表示这些能力已经迁入 Panda。

本机使用 WSL `vla-lab` 中的 `/home/researcher/openpi-venv/bin/python`。从项目根目录运行，例如：

```bash
python -m predictive_guard.workbench_training_audit \
  --recording results/panda_supervision_fix_20261122_v5_pilot/9403_push_drop \
  --output results/new_clean_pilot_audit
```

输出目录必须是新目录；已有运行不可覆盖。当前训练入口拒绝用 v3/v4 开始新训练。监督协议升级为 `panda-rgbd-lidar/action-chunks-v5`，新增 `WorkbenchConfig.clean_supervision=True`；分类与深度渲染关闭 MSAA，模拟传感器噪声、缺测和延迟保留。`offline_truth.npz` 额外保存广义状态用于速度独立复核，模型输入不含这些真值。两预测器和传感器组合没有改变。

以后新采集的 pilot 可用（本轮没有运行此命令批量采集）：

```bash
python -m predictive_guard.workbench_interaction_experiment pilot \
  --output results/new_clean_pilot --clean-supervision
```

历史训练命令和冻结实现仍在旧运行目录中。已从活动源码删除错误的旧重标注器、旧模型微调入口和旧候选对比绘图入口；它们的精确副本保存在历史运行的 `implementation/` 中。模型中的可选配置写入检查点，旧模型仍可加载。

## 历史对象级与移动原型

2026-11-15 最新修正：先阅读 [项目目标](../PROJECT_INTENT.md) 与 [观测来源说明](../docs/OBSERVATION_BOUNDARY_20261115.md)。宇树只是规格参考。当前移动测试入口使用传感器坐标系点云、正常工作 IMU 和因果状态估计，在线检查只使用已观测地面，不读取泳池标注。此前 [训练测试记录](../docs/SIMULATION_TESTING_20261115.md) 是旧前提下的历史结果；其模型、成绩与校准不能直接用于新的观测协议。

当前实现前三步：获取 action chunk、预测尚未执行的机器人/物体轨迹、逐步检查配置好的约束。第四、五步只有 `ControllerGateway`、`FeedbackReplanner` 接口，尚无动作下发、文本生成或闭环重规划代码。

## 1. 模块与运行链路

| 文件 | 已实现内容 |
| --- | --- |
| `policy.py` | 官方 OpenPI 本地 WebSocket 客户端适配，获得真实动作数组 |
| `types.py` | 动作语义、时钟、轨迹、几何、预测范围与步骤报告 |
| `models.py` | 系统 GRU + 残差 MLP，环境共享对象 GRU + 残差 MLP，耦合多步预测 |
| `data.py` | 不启用 pickle 的 NPZ 轨迹、因果窗口与独立轨迹组检查 |
| `training.py` | 归一化、多步训练、梯度裁剪、验证、版本化保存/加载 |
| `calibration.py` | 留出轨迹组上的整段预测误差校准 |
| `adaptive.py` | 两个 RLS 残差头，按每个实测执行步骤立即更新参数 |
| `online.py` | 有界后台更新队列，神经模型增量训练、验证、校准、切换 |
| `safety.py` | 同时刻相对运动的扫掠球碰撞检查、机器人状态边界 |
| `pipeline.py` | 最新状态、剩余动作、模型版本和时限检查；返回安全前缀 |
| `cli.py` | 离线训练、校准和录制片段分析 |
| `radar.py` | 可配置滚动 LiDAR 原始传感器帧、已有 SDK 数据转换工具、点云检测与因果跟踪 |
| `perception.py` | 带时序的 IMU 输入、因果积分与平移点到面匹配、观测地面图和估计误差 |
| `simulation.py` / `experiment.py` | MuJoCo 轨迹采集、训练、独立校准、未来风险评估 |

`OpenPIPolicy.propose()` 返回的动作必须是 checkpoint 实际输出的控制维度。`ActionSpec.identity` 绑定控制器、归一化/物理单位及动作约定，不能因为两个数组维度相同就混用。OpenPI 的模型 padding 维度也不能当成控制维度。

`propose_and_inspect()` 在 VLA 返回后重新获取最新状态；`already_executed_steps` 指已执行的原动作个数。预测从当前实测状态开始，只输入剩余动作。调用方还须统计已经不可撤回的命令；本轮未实现控制队列管理。

## 2. 两个模型如何联合预测

系统模型输入机器人历史、物体聚合上下文与控制，输出实际机器人状态增量。环境模型输入对象自身、对象聚合、机器人和动作，并接收系统模型预测的下一机器人状态，输出每个对象的状态增量。两个模型以预测状态共同推进下一步，各自保留递归隐状态。

这对应受控状态转移近似 `z_next = F(z, action)`。`z` 包含联合状态与历史编码；不是忽略动作的固定 DTMC，也没有假设图像观测本身天然满足马尔科夫性。当前模型提供条件均值与校准范围，没有实现离散转移矩阵或 PRISM 概率模型检查。

训练损失是整个预测 horizon 的机器人和对象归一化均方误差。训练和推理都用自由滚动，未来真实状态只作为训练标签。校准尺度使用训练集通道标准差；它不是模型自动学到的置信度。

## 3. 实时更新：每条实测转移更新一次

变化分成两个层次：物体移动通过每次新状态输入体现；摩擦、负载、运动规律、执行偏差等变化通过参数适配体现。

`AdaptiveJointPredictor` 给两个神经模型各增加一个可更新的线性残差头。输入使用主模型的归一化尺度；环境头也依赖修正后的机器人预测，避免两个模型完全独立。每次实际执行动作并获得后续实测状态，就用 RLS 的秩一更新修正参数，无需重新遍历数据或反向传播整个网络。

默认遗忘因子为 `0.98`，按样本逐渐降低旧数据权重。系统头按每个真实转移更新，对象共享头按每个对象样本更新；它不是固定的秒数。校正量有可配置裁剪。更新拒绝错误时间间隔、对象身份变化、过期观测、重复转移及记录中不一致的动作/前态。RLS 不等于完整 ALPaCA 复现，也没有学习 ALPaCA 的元先验。

新默认行为还用过往实测转移上的修正前/后误差估计采纳权重；参数始终更新，预测修正的幅度随实际帮助程度调整。传感器观测年龄有独立预算，不要求雷达与控制器同频。单步误差改善不等于整段预测必然改善，本轮保留了直接在线修正退化的结果。

```python
import torch
from predictive_guard import AdaptiveJointPredictor, PredictiveGuard
from predictive_guard.calibration import Calibration
from predictive_guard.training import load_model

torch.set_num_threads(1)
model = load_model("model.pt")
calibration = Calibration.load("calibration.json")
predictor = AdaptiveJointPredictor(model, calibration, forgetting=0.98)
guard = PredictiveGuard(predictor, calibration, geometry, model.action_spec)
report = guard.inspect(chunk, current_history, checked_at=current_clock)
guard.observe_transition(before_history, actually_applied_action, after_history)
```

其中 `geometry`、`chunk`、两份历史和时钟由部署侧提供。`after_history` 是真实执行一个控制周期后的状态；不能把 `report.trace` 的预测当成新标签。这段示例仅说明调用关系，不含执行动作代码。

预测与 RLS 更新持有短互斥锁，一次预测中的参数一致。Python/PyTorch、锁等待、输入大小和资源竞争仍会影响尾延迟，尚无硬实时保证；截止时间检查是超时后返回 `unknown`，不会抢占已经运行的网络。

### 参数变了，旧校准怎么办

不能直接修改模型后继续声称旧误差范围有效。这里保留一个已校准的固定神经模型作为锚点，返回：

```text
中心 = 在线适配后的预测
半宽 = 原校准半宽 + |新中心 - 原中心| + 额外的递推估计不确定性裕量
```

逐坐标包含关系保证新范围包含原校准范围；额外裕量只是经验性保护项，不是新的覆盖率定理。`adaptation_id` 单独记录在线更新次数，`model_id` 明确表示校准锚点。这样允许立即改善点预测，但不会凭一次在线拟合就缩小可用的安全范围。

每次真实转移还检查基准预测残差。若突破原校准范围，适配继续进行，但 `safe` 降为 `unknown`；预测到的 `risk` 仍可报告。重新校准和重建预测器后才恢复正常标签。任意分布突变、尚未观测到的危险都不因此获得保证。

`OnlineAdapter.submit(training, calibration, validation)` 提供较慢的整网增量更新：后台复制主模型，冻结归一化尺度，小学习率训练，通过新验证轨迹的误差检查，再用新校准组校准并同时发布。默认同时重建快速 RLS 头。失败或排队过多时保留当前模型。调用方采集与划分轨迹组；代码不会把相邻窗口伪装成独立回合。

## 4. 三值安全检查与输出

当前实现明确的几何不变量，对应有限未来区间内始终保持分离/状态不越界这一类性质，没有实现任意 STL 公式解析。

- `safe`：配置约束在给定预测范围内均满足。
- `risk`：名义预测已违反某条配置约束，不代表所有可能未来都必定危险。
- `unknown`：预测范围跨过安全边界，或状态、模型、校准、几何、时限不足以确认安全。

每个控制周期都用机器人与对象的**同时刻相对运动**计算最小球间距；不是独立比较两条路径上任意两个点，也不是只比较终点。误差按整段校准结果扩张，初始位置误差可通过 `observation_error_m` 提供。机器人状态边界另外检查。允许接触的对象对可以排除，但全部排除且无其他约束时返回 `unknown`。

机器人必须提供覆盖相关连杆/夹持物的球体及真实米制 xyz 通道。关节角不能作为球心坐标。球体不覆盖整臂就只能检查所覆盖部位。对象半径必须是合理包围半径；预测点之间采用线性球心插值，尚未覆盖真实曲线、接触形变、旋转扫掠、自碰撞或制动可恢复性。

报告下标从零开始。例如 `safe_prefix_steps=2, first_blocked_step=2, first_risk_step=3` 表示剩余动作中只有前两步可确认，第三步不能确认，第四步预测有风险。第一个阻塞点之后的结果只解释原候选轨迹，不构成对后续动作的执行许可。已执行个数非零时，两个 `first_*` 仍使用原 action chunk 下标。

## 5. 数据格式与训练

Python 3.11–3.13，NumPy、PyTorch；使用 `python -m predictive_guard --help` 查看命令。OpenPI 客户端另取官方 `vendor/openpi/packages/openpi-client`，仅在连接本地 VLA 时需要。本轮使用现成 WSL Python 3.11.17 / PyTorch 2.7.1 / NumPy 1.26.4，未另装环境。

每条 `Episode` 保存为无 pickle 的 NPZ：

| 字段 | 形状/意义 |
| --- | --- |
| `times` | `[T]`，严格递增，与模型周期一致 |
| `robot` | `[T,R]`，当时可获得的机器人状态估计与上下文；不是未来真值 |
| `environment` | `[T,N,E]`，前六维是同一坐标系的 xyz 和线速度 |
| `actions` | `[T-1,A]`，第 t 项是从状态 t 到 t+1 真正应用的控制 |
| `metadata` | JSON 字符串：`object_ids, group, action_identity, source, frame` |

新 NPZ 还包含 `truth_robot`、`truth_environment`、`observed_at` 和 `valid`。历史输入使用传感器观测，训练标签和校准比较使用物理真值；旧录制没有真值字段时保持兼容，等价于将其原状态视为标签。`robot_prediction_dim`、`object_prediction_dim` 可指定哪些前部通道需要预测，其他传感器/地图特征作为上下文保留。仿真中新型号的输入布局见测试说明。

新的 `perception_json` 保存每个时刻的 `PerceptionSnapshot`，包括自身估计是否有效、位置/速度误差估计、地面格子的观测时间、点数、高度与高度误差。`Episode.history()` 只附带所请求时刻的快照，未来观测不进入当前检查。陌生环境入口启用 `GeometrySpec.require_perception`：缺少快照、自身定位退化或陈旧时不能返回安全。已观测下陷与预测扫掠区域相交可给出风险，未观测或过期地面保持 unknown；没有用未命中点云补出一片安全地面。

对于本轮米制几何规则，可调用 `calibrate_safety_margins(model, episodes, geometries)`，直接校准未来最小安全间距的单侧高估误差；它绑定模型和规则结构，不是整个状态向量的误差界，也不能用于任意单位的关节/力约束。相关 CLI 场景入口为 `python -m predictive_guard.experiment --help`。

`Episode.save/load` 负责序列化。当前一批训练与一份校准要求固定对象数；推理不支持凭空新增、缺失或未建几何的对象。对象可附加接触、质量、类型等数值通道，但训练和部署必须有一致定义。

模型配置示例：

```json
{
  "robot_dim": 3, "object_dim": 6, "action_dim": 3,
  "action_identity": "example/controller-v1", "period_s": 0.05,
  "source": "example/estimated-states-v1", "frame": "world",
  "history_steps": 5, "horizon": 10, "hidden_dim": 64
}
```

这只是格式例子，三个机器人通道仅可表示一个点，不能代表完整机械臂。实际部署按控制器与观测适配修改，不能原样套用 π0.5 的所有 checkpoint。

```bash
python -m predictive_guard train --config config.json --episodes train01.npz train02.npz --validation validation01.npz --output model.pt
python -m predictive_guard calibrate --model model.pt --episodes cal01.npz cal02.npz cal03.npz cal04.npz cal05.npz cal06.npz cal07.npz cal08.npz cal09.npz --output calibration.json
python -m predictive_guard inspect --model model.pt --calibration calibration.json --episode heldout.npz --at 8 --actions candidate_actions.json --geometry geometry.json --output report.json
```

`candidate_actions.json` 是二维动作数组，不能放入未来真实状态。`inspect` 是录制快照分析，使用记录时钟，不代表在线延迟实测。几何例子：

```json
{
  "robot_bodies": [{"name": "tool", "position_indices": [0,1,2], "radius_m": 0.05}],
  "object_radii_m": {"obstacle": 0.1}, "frame": "world",
  "minimum_clearance_m": 0.02, "observation_error_m": 0.0
}
```

轨迹组 `group` 必须代表真正独立的采集回合/场景组。不能把同一条长轨迹切成多段就声称独立。训练、验证选择、校准、最终测试按组分开，归一化只拟合训练集。校准对每个组的所有窗口、全部未来步骤、机器人与对象的归一化绝对误差取最大值，再取有限样本上分位数。默认 `alpha=0.1` 至少需要 9 个独立组；样本不足直接报错，不把大量相关窗口充数。

覆盖率解释依赖组级可交换性/一致数据机制，不自动覆盖开放环境分布变化。估计状态和真实状态也需区别：训练标签若只是有偏跟踪输出，学到的是该输出；想预测真实物理位置需仿真真值或可靠实测标签。`source` 区分仿真真值与感知估计，混用时返回 `unknown`。

## 6. 本轮验证范围

小规模检查覆盖学习与分析器回归，以及原始点云、因果状态估计、观测地面和感知快照隔离。新的 MuJoCo 入口已经接入基本感知误差，但仍是受限移动测试平台；视觉语义、完整机械臂、多对象未知尺寸与端到端误差验证尚未完成。小诊断不代表已在真实 π0.5、RoboCasa 或机器人上证明效果；最新记录见观测来源说明。
