# 本地实验与复现

项目当前研究动作条件下的连续轨迹预测。Panda 双模型预测机械臂和环境运动，接触多轨迹试验在独立的 MuJoCo 推杆场景中运行。

## 环境与运行

Windows 工作区使用 `.venv312`。运行试验需要 Python 3.12、NumPy、SciPy 与 MuJoCo。每次试验使用新目录，例如

```powershell
& .venv312/Scripts/python.exe -m predictive_guard.contact_trajectory_study --output results/contact_trajectory_new
```

运行时的预测输入来自已送达的深度观测、编码器估计与候选动作。仿真真值用于传感器生成、离线训练与评分。最近一次接触试验仅验证仿真轨迹预测，Panda 默认链路、PRISM 和实时闭环仍待接入。

## 实验资料

- 当前接触多轨迹结果在本地 `results/contact_trajectories_20261208_v3/`。
- Panda 双模型基线检查点在本地 `results/panda_precontact_expansion_20261122_v11/train_message/best.pt`。
- 旧语义契约原型独立归档在 [spec-evolve-for-vla](https://github.com/okcomputer2000/spec-evolve-for-vla)。
