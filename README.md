# 基于 YOLOv8 的轻量化门禁宠物识别系统

面向餐厅入口等场景的本地视觉监控项目，使用 YOLOv8 检测行人、猫和狗，通过多目标追踪和虚拟计数线统计进出人流，并在发现宠物时提供页面及语音告警。

## 功能

- 摄像头或本地视频推理，浏览器实时查看 MJPEG 视频流。
- 双模型检测：`best.pt` 用于自定义猫检测，`yolov8n.pt` 用于行人和狗检测。
- 自实现目标追踪器，包含卡尔曼滤波、匈牙利匹配和 IoU 数据关联。
- 虚拟线越线计数，展示进入人数、离开人数和当前人数估计。
- 宠物告警记录、冷却间隔及浏览器中文语音播报。
- 页面查看运行状态，支持暂停、恢复和重置计数。

## 项目结构

| 文件 | 说明 |
| --- | --- |
| `app.py` | Flask 服务、模型加载、视频处理与 HTTP 接口 |
| `config.py` | 视频源、模型路径、检测阈值、计数线和服务配置 |
| `tracker.py` | 多目标追踪实现 |
| `templates/index.html` | 监控页面、统计展示和语音告警 |
| `best.pt` | 项目自定义猫检测权重，约 6.3 MB |
| `yolov8n.pt` | YOLOv8n 通用预训练权重，约 6.5 MB |
| `requirements.txt` | Python 运行依赖 |

## 快速启动

需要 Python 3.10+、可用的摄像头或本地视频，以及支持 MJPEG 和语音合成的现代浏览器。当前程序使用 CPU 推理。

在项目根目录执行以下命令（Windows PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

启动后打开 <http://localhost:5000/>，按 `Ctrl+C` 停止服务。

两个模型文件均已随仓库提供。请在项目根目录启动程序，以便解析默认模型路径。

## 常用配置

修改 `config.py` 后重启服务：

| 配置 | 默认值 | 作用 |
| --- | --- | --- |
| `CAMERA_SOURCE` | `0` | 摄像头索引；也可设为本地视频路径 |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | `960` / `540` | 处理帧尺寸 |
| `PERSON_CONFIDENCE` | `0.5` | 行人检测置信度 |
| `PET_CONFIDENCE` | `0.4` | 宠物检测置信度 |
| `LINE_POSITION` | `0.4` | 计数线在帧高度中的比例 |
| `ALERT_COOLDOWN` | `5.0` | 宠物告警冷却时间，单位秒 |
| `FLASK_HOST` / `FLASK_PORT` | `0.0.0.0` / `5000` | 服务监听地址和端口 |

本地视频示例：

```python
CAMERA_SOURCE = r"C:\videos\test_video.mp4"
```

页面中的视频源选择仅显示提示；实际切换需要修改 `CAMERA_SOURCE` 并重启程序。语音播报使用浏览器提供的语音合成功能，中文语音是否可用取决于浏览器与操作系统。

## HTTP 接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/` | 监控页面 |
| GET | `/video_feed` | MJPEG 视频流 |
| GET | `/api/stats` | 当前统计及运行状态 |
| GET | `/api/alerts?since=0` | 增量获取宠物告警 |
| POST | `/api/control` | JSON 控制命令：`reset_counts`、`stop`、`start` |

缓存、虚拟环境、本机配置及录制视频由 `.gitignore` 排除。
