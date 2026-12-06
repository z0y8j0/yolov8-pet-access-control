# YOLOv8 门禁宠物识别与人流统计

基于 YOLOv8、OpenCV 和 Flask 的本地视觉监控项目。检测行人和猫狗，以目标追踪及越线计数统计人流，通过 Web 页面展示画面、状态与宠物告警。

![监控页面](docs/screenshots/monitor.png)

| 实际模型输出帧 | 暂停与恢复控制 |
| --- | --- |
| ![猫咪示例推理](docs/screenshots/detection.jpg) | ![监控暂停](docs/screenshots/paused.png) |

演示使用 scikit-image 的 Chelsea 猫咪图片进行真实 CPU 推理，展示检测与告警链路；不是现场监控录像，也不用于衡量多目标追踪精度。图片作者 Stefan van der Walt，CC0。

## 已实现

- **双模型检测**：`best.pt` 与 `yolov8n.pt`，跨模型合并重复宠物框。
- **行人追踪与计数**：卡尔曼滤波、匈牙利匹配及虚拟线越线统计。
- **实时页面**：MJPEG 视频流、人数、帧率、告警记录及浏览器语音提示。
- **运行控制**：暂停/恢复复用同一工作线程；切换视频源时释放旧设备并打开新设备。
- **本地视频输入**：命令行指定摄像头、视频或示例图片，文件结束后重新读取。

## 快速启动

建议 Python 3.10+，需摄像头或本地视频。默认使用 CPU 推理，模型文件已提供。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

打开 <http://127.0.0.1:5000/>。页面可切换摄像头 0/1，并暂停、恢复或重置计数。

使用自己的虚拟环境指定视频或摄像头：

```powershell
.\.venv\Scripts\python.exe app.py --source "C:\videos\demo.mp4"
.\.venv\Scripts\python.exe app.py --source 1
```

请在项目根目录启动。浏览器语音效果取决于系统已安装的中文语音。

## 实现流程

```text
视频源 → YOLO 双模型检测 → 合并重复宠物框
                       → 行人追踪 → 越线计数
                       → 宠物告警 → MJPEG / JSON → 浏览器
```

| 文件 | 职责 |
| --- | --- |
| `app.py` | 模型加载、视频线程、检测与 Web 接口 |
| `tracker.py` | 运动预测、数据关联和轨迹生命周期 |
| `config.py` | 阈值、计数线、视频源和告警间隔 |
| `templates/index.html` | 视频、统计、控制及语音告警 |
| `tests/test_controls.py` | 无摄像头控制回归测试 |

## 配置与接口

`config.py` 可设置置信度、计数线、处理尺寸与告警间隔。`PET_HOST`、`PET_PORT` 可覆盖地址与端口，默认仅监听本机。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/video_feed` | MJPEG 视频流 |
| GET | `/api/stats` | 统计与状态 |
| GET | `/api/alerts?since=0` | 增量告警 |
| POST | `/api/control` | `start`、`stop`、`reset_counts` |
| POST | `/api/source` | `{"source": 1}` 或已有本地文件路径 |

## 验证与改进方向

```powershell
python -m unittest discover -s tests -v
```

控制测试使用模拟采集设备，覆盖暂停/恢复、设备切换释放、无效输入及双模型重复框抑制；检测截图另用实际权重生成。[验证说明](docs/verification.md)。

后续计划：补充实景视频检测/追踪评估、优化遮挡场景，测量不同设备上的推理性能。

缓存、录制视频、虚拟环境和本机配置由 `.gitignore` 排除。
