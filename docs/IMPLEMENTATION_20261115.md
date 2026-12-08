# 双模型实现、实时更新与参考代码

日期：2026-11-15。范围：完成步骤 1–3 的代码与小规模工程验证，步骤 4–5 只留接口。本文记录真实实现和阅读依据，不把其他项目的性能当作本项目结果。

## 已完成的链路

1. `OpenPIPolicy` 调用官方本地 OpenPI 客户端，得到带明确动作语义与周期的 chunk。已有本地模型资源保持不变；本轮没有启动完整 VLA。
2. 两个小 GRU/MLP 分别预测系统与对象状态，输入共享联合上下文。环境模型依赖下一机器人状态，下一步系统模型继续依赖更新后的环境状态；两者使用实际转移训练并自由滚动预测。
3. 按剩余动作分析连续步骤内的相对扫掠运动，检查分离与状态边界，输出三值、原 chunk 下标、安全前缀和见证。错误、缺失、陈旧、超时或范围跨界均可导致 `unknown`。
4. 两个快速 RLS 残差头支持每条真实转移立即更新。后台整网更新和重新校准也已实现；控制器、风险文本、反馈后重检仍只有协议。

## 参考了哪些代码，如何使用

| 来源与固定版本 | 本轮核对内容 | 采用的工程思想 |
| --- | --- | --- |
| [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)，本地 `openpi-client` | 官方客户端、LIBERO 动作/观测适配 | 复用本地推理接口，显式绑定物理动作语义，VLA 返回后获取新状态 |
| [FutureRTC LIBERO 分支](https://github.com/JianghaiSCU/FutureRTC/tree/57310be57b13cb2284d25c9ab7f636e9cf77fa90) | README、训练/动作空间说明；真实分支部署代码见此前调研 | 轻量状态预测、动作空间转换、实际执行进度与预测起点对齐；没有照搬其完整算法 |
| [ProbGuard](https://github.com/haoyuwang99/ProbGuard/tree/134e15f461c14b14db45f46f0f94d898ec6d699a) | 轨迹抽象 → DTMC → PRISM 的公开流程 | 学习转移与前瞻分析；本实现是受控连续状态近似，没有复现其 DTMC/PRISM 栈 |
| [ALPaCA](https://github.com/StanfordASL/ALPaCA/blob/d06391a1bf11beda573078a6a1d62418aac367c4/main/alpaca.py) | `AdaptiveDynamics`、`blr_update_np`、`incorporate_transition` | 稳定基础表示 + 少量在线更新参数；本实现使用归一化联合状态特征和 RLS 残差头，没有 ALPaCA 元训练 |
| [River](https://github.com/online-ml/river/blob/115df63c9cd57f904dd3a6d586b6cf32d2c1b2c8/river/linear_model/bayesian_lin_reg.py) | `learn_one`、秩一更新、逐渐遗忘与预测分布 | 每个新样本即可更新，不等整批训练；本实现独立实现标准向量输出 RLS，没有新增 River 依赖 |
| [robosuite](https://robosuite.ai/docs/modules/controllers.html)、[libfranka](https://frankarobotics.github.io/libfranka/0.15.0/classfranka_1_1Robot.html) | 动作频率、仿真/控制周期、底层回调 | 预测控制参考执行后的真实状态，小模型不替代高频伺服 |

ALPaCA、RLS、递推贝叶斯回归属于成熟工程基础，不冒充最近一年论文；近期研究沿用 [2026-11-09 调研](CONTINUOUS_EXECUTION_REVIEW_20261109.md) 中的 FutureRTC、DREAM-Chunk、执行安全和预测监控相关工作。GitHub `craig-m-k/Recursive-least-squares` 元信息已确认，但 notebook 获取遇到限流，没有把它列为已阅读算法实现。

## 为什么是受控马尔科夫近似

对当前联合状态和历史隐状态 `z`，用候选控制 `a` 预测 `z_next`。这比不带动作的离散链更符合“同一场景下检查不同 action chunk”。真实系统的隐藏接触、遮挡和迟滞可能不满足这个有限表示的马尔科夫假设，所以保留历史编码与 `unknown`，不宣称建模已完备。

## 为什么增加逐步参数更新

物体的位置每个观测周期都刷新，模型参数则负责它如何演化。动态环境不要求每次从头训练所有网络权重。采用两个按真实转移更新的 RLS 残差头，参数可以在每步后立即改变；遗忘因子适应近期变化。系统校正先进入环境预测，两者保持交互。

安全范围不能随在线拟合任意变窄。实现保留一个明确版本的校准锚点，用坐标范围包含关系保存原误差集，再额外添加递推估计裕量。已经观察到的超界会使后续 `safe` 变成 `unknown`，等待重新校准；这是一种保守的工程选择，并不证明任意动态环境下仍有校准覆盖率。

后台通道用完整轨迹组增量训练两张网络，验证通过后重新校准，同时切换模型和校准。独立验证组用于接受/拒绝，独立校准组用于误差范围，不能用同一组数据同时做这两件事。默认发布后重置并继续使用快速头，避免旧头与新归一化/基模型混用。

## 小规模工程验证记录

环境：现有 WSL `vla-lab`，Python 3.11.17、PyTorch 2.7.1+cu126、NumPy 1.26.4。仅 CPU 小网络/合成数据检查，没有下载权重或启动大规模实验。

命令：

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

检查范围：三值和前缀；中途碰撞；同一时刻相对运动；状态边界；缺失/过期/错误动作语义/截止时间；本地客户端适配；自由滚动训练下降；两个模型的相互影响；轨迹/权重保存加载；组级校准与有限样本不足；后台更新发布与拒绝；逐转移 RLS 和安全范围包含。

本轮最终通过 **23 项检查，unittest 汇总耗时 2.376 秒**；这是整组工程检查的时间，不是模型推理时延。还包含录制数据与权重的 CLI 校准/检查链路，以及遗忘因子对运动规律变化的跟踪检查。

这些检查验证代码行为，不是 π0.5 安全率、物理预测误差或实时尾延迟结果。下一步需要在仿真中采集真正应用的控制及实际状态，建立与 checkpoint 匹配的模型和几何，再测效果。用户未要求本轮进行该规模实验。
