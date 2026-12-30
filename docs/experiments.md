# 标定、测距和回放

## 参数边界

- 站在支架后，A 是右镜头 3-1.1，B 是左镜头 3-1.2.2，均为 1280 × 720。更换插口或调整焦距后需复查顺序和内参。
- [intrinsics.json](../config/intrinsics.json) 保存 V2 硬板标定的 K1、D1、K2、D2。[extrinsics.json](../config/extrinsics.json) 保存 A 到 B 的 R、T。T 使用米，基线约束为估测的 102.5 mm。绝对距离尚未验证。支架发生相对移动后要重新校正外参。
- 三维坐标以 A 光心为原点，X 向右、Y 向下、Z 向前。core.geometry 输出米，测距页显示毫米。仅用左右同名角点和固定参数恢复三维坐标。格长与卷尺读数只用于对照。单目 PnP 用于姿态提示及标定诊断。
- reference-v1.json 仅供历史对比，旧版重新计算的参数保存在 data/legacy，不覆盖当前配置。

## 现场操作

1. [标定板](AMS-Charuco-A4.pdf) 使用 A4 横向实际尺寸打印，贴在平板上并检查横纵尺寸。ChArUco 7 × 5，格长 36 mm、标记 26 mm。
2. 标定页保存每组图像、角点、接口、时间戳和操作记录。用第 3、8、12、18、24、29 组做独立验证，其余 24 组拟合。恢复会话需要完整的 data/calibration/V2 目录。求解结果写到 results 下，不自动替换 config。
3. 测距页首次启动时把配置快照保存到 data/measurements 下。参数变化后使用新目录。输入从右侧 A 镜头前缘中心到印刷棋盘中心的直距，前缘近似光心。没有卷尺时留空。保持板面静止，每批目标为 30 对有效画面。
4. 远处小板可切换增强或远距模式。识别率、跨格尺寸偏差、平面拟合误差与绝对测距误差分别统计。

## 离线工具

以下命令从仓库根目录运行。新设备没有历史数据时可用合成测试。V1 历史回归仅在本机有 data/calibration/V1/samples.json 时运行。

| 命令 | 用途 |
|---|---|
| python -m experiments.calibration.make_board | Windows 生成标定板，需要黑体字体 |
| python -m experiments.calibration.report | 从最新标定报告导出逐组 CSV 及对比表 |
| python -m experiments.measurement.four freeze | 在清空标定板和运动物体后重新采集背景，固定四种对照方案 |
| python -m experiments.measurement.four_report | 导出最近的四方案测距报告 |
| python -m experiments.measurement.capture 150 | 采集新的原始双目批次到 data/captures，150 是估放厘米标签 |

历史四距离实验保存在 data/calibration/baseline-checks/20261229-152620-068971。以下示例在批次副本上运行，统计文件会写回目标目录。回放只使用该次采集保存的参数。普通模式可加 --redetect 重新识别原图。回放支持 enhanced 和 small。

~~~powershell
$batch = '替换成原始批次副本的路径'
python -m experiments.measurement.summarize $batch
python -m experiments.measurement.replay $batch enhanced --workers 4
python -m experiments.measurement.summarize "$batch/enhanced"
python -m experiments.measurement.compare $batch
~~~

experiments.calibration.historical_report 仅适用于 2026 年 12 月 29 日的归档。三方案历史实验通过 experiments.measurement.legacy 在 19193 运行，报告通过 experiments.measurement.legacy_report 生成。旧版基线和当前固定参数测距各自独立。
