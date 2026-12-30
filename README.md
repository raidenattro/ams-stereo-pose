# AMS 双目姿态识别

两路 USB 摄像头连接 BM1688。盒子负责双路采集、按接收时间匹配帧和 YOLOv8 人体关键点推理。电脑负责标定、三维测距和实验回放。共用的三维算法可在两端导入。当前盒子服务输出二维关键点，尚未启用实时三维输出。

## 电脑端

首次连接时，在 desktop/box.local.txt 中填写盒子的链路本地 IPv6 地址，省略百分号及接口号。也可以设置环境变量 AMS_BOX_IPV6。设备地址文件已加入 Git 忽略清单。

在工程根目录使用 Python 3.13 安装依赖，之后双击 [desktop/start.cmd](desktop/start.cmd)。启动器沿用本机已验证的 SSH 主机密钥别名，经有线网络连接盒子。保持 SSH 窗口打开。

~~~powershell
python -m pip install -r desktop/requirements.txt
python -m unittest discover -s tests -v
~~~

| Windows 命令 | 页面 | 本机端口 |
|---|---|---|
| desktop\start.cmd preview | 双目二维预览 | 19188 |
| desktop\start.cmd calibrate | 30 组硬板标定 | 19191 |
| desktop\start.cmd range | 当前 V2 候选参数测距 | 19190 |
| desktop\start.cmd legacy | 旧版 20 组标定及单人重建原型 | 19189 |
| desktop\start.cmd four | 复查已冻结的四方案实验 | 19192 |

已有 SSH 隧道时，可在根目录运行 `python -m desktop.app range` 或 `python -m desktop.app calibrate`，再打开相应页面。更换设备时请先核实主机密钥及本机别名。

## 工程目录

| 目录 | 内容 |
|---|---|
| [edge](edge) | USB 采集程序、独立推理模块、模型校验、预览服务 |
| [core](core) | 几何、骨骼三角测量、标定、特征校正和格距验证 |
| [config](config) | V2 内参、固定的候选外参、旧版比较基准 |
| [desktop](desktop) | 启动入口、帧读取、采集、存储和网页 |
| [experiments](experiments) | 旧版实验、离线回放及报告工具 |
| [tests](tests) | 合成数据、参数一致性及本地历史回归验证 |
| data | 本机数据，独立备份，不进入 Git |

[标定及测量说明](docs/experiments.md) · [打印标定板](docs/AMS-Charuco-A4.pdf) · [第三方组件](THIRD_PARTY.md)

## 盒子端

工程位于 `~/workspace/ams-stereo-pose`。系统提供 Sophon SAIL、Sophon OpenCV、NumPy、Python 3.8、gcc、fuser 和 curl。相机访问沿用设备上已有的非交互 sudo 权限。独立模型文件 `edge/models/BM1688/yolov8s-pose_fp16_1b_2core.bmodel` 需要单独复制。以下自检不打开相机。

~~~bash
cd ~/workspace/ams-stereo-pose
export PYTHONPATH=/opt/sophon/sophon-opencv-latest/opencv-python
python3 -m unittest tests.test_profile
cd edge
sha256sum -c models/SHA256SUMS
python3 smoke_test.py
~~~

需要预览时通过电脑端启动器连接，或在盒子 edge 目录执行 `bash run.sh`。服务仅监听回环地址，在收到客户端帧请求后采集。接收时间差超过 20 ms 的帧不配对。两台相机没有硬件触发同步。

## 同步与备份

两端 origin 均为 [raidenattro/ams-stereo-pose](https://github.com/raidenattro/ams-stereo-pose)。本地提交和设备部署不会自动发布到 GitHub。集成时使用中文提交说明。

盒子离线时，可在电脑根目录执行 `git bundle create ams.bundle main`，经 SSH 把文件传到盒子用户主目录。确认设备工作区干净后，在设备仓库执行 `git fetch ~/ams.bundle main` 和 `git merge --ff-only FETCH_HEAD`。只有模型校验值变化时才需另行同步模型。请单独备份 data 目录和模型权重。
