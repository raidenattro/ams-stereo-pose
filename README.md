# AMS Stereo Pose

电脑和 BM1688 共用一个 Git 工程。日常开发在电脑端 main 分支进行，盒子运行同一提交的 edge 目录。盒子无需其他应用的工作区、模型路径或服务。

## 目录与启动

- [edge](edge) 包含 USB 采集、时间戳配对、YOLOv8 Pose 推理及双路预览。服务仅监听盒子本机 19188。两路按最近时间戳配对，间隔超过 20 ms 的帧不配对。未使用硬件触发。
- [desktop](desktop) 包含标定、测距、三维重建原型和离线回放。Windows 上双击 [preview.cmd](desktop/preview.cmd)，通过 SSH 启动并转发 19188。当前脚本沿用本机已验证的主机密钥别名和设备地址。
- [calibrate-v2.cmd](desktop/calibrate-v2.cmd) 打开 19191 标定页。[标定说明](desktop/calibration/README.md) 记录 V2 内参和预留验证方案。19189 和 19190 属于旧实验。四个距离使用固定的 V2 内参、独立的候选外参和估测基线，未验证绝对距离。
- [inference.py](edge/inference.py) 只保留预处理、芯片推理和关键点后处理。来源及声明见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 首次准备

电脑端以 Python 3.13 在 desktop 中运行以下命令。原始样本和历史实验输出保存在本机，不跟随 Git 克隆同步。

```powershell
python -m pip install -r requirements.txt
python -m unittest test_stereo test_range test_calib_v2
```

盒子使用已安装的 Sophon SAIL、Sophon OpenCV、NumPy、Python 3.8、gcc、fuser 和 curl。实时采集沿用当前设备的非交互 sudo 权限。模型在电脑和盒子各有一份，路径均为 edge/models/BM1688/yolov8s-pose_fp16_1b_2core.bmodel。新设备需要单独复制这份文件。启动时会校验 SHA-256。以下命令在盒子工程根目录执行，离线自检使用合成图，不开启摄像头。

```bash
cd edge
sha256sum -c models/SHA256SUMS
PYTHONPATH=/opt/sophon/sophon-opencv-latest/opencv-python python3 smoke_test.py
bash run.sh
```

只有客户端访问 /frame 时才采集摄像头画面。盒子启动脚本不会管理其他服务。不要同时运行多个采集程序。

## 设备同步

首次部署使用本地 Git bundle 导入，电脑与盒子都未绑定云端仓库。后续可在电脑工程根目录执行 `git bundle create ams.bundle main`，经 SSH 将文件传至盒子用户主目录。在盒子 ~/workspace/ams-stereo-pose 中确认工作区干净，再执行 `git fetch ~/ams.bundle main` 和 `git merge --ff-only FETCH_HEAD`。如模型校验值变化，另外同步模型。正在运行的进程需在合适时间重新启动才会使用新代码。

## 数据范围

Git 包含标定板 PDF、V1 回归角点、V2 内参、固定实验外参和模型校验文件。模型权重、原始双目照片、采集日志、测距批次和自动生成的二进制均不提交。请单独备份这些文件。如果需要恢复 V2 标定会话，需同时恢复 desktop/calibration/V2 下的 events、samples 与 results。
