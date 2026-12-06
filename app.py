"""
餐厅智能门禁监控系统 — 主程序（纯 Flask 版）
============================================
基于 Flask 的 Web 应用，集成：
  - YOLO 目标检测（行人 + 猫狗）
  - DeepSORT 多目标追踪（自实现）
  - 虚拟线越线人流量计数
  - 猫狗检测语音告警

无需 flask-socketio 等额外依赖。视频用 MJPEG 流，数据用 AJAX 轮询。

启动方式:
    python app.py
    浏览器访问 http://localhost:5000
"""

# ===== 强制禁用 CUDA，使用 CPU 推理（避免 CUDA/torchvision 版本冲突）=====
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
import numpy as np
import threading
import time
import base64
import os
import sys
from pathlib import Path
import logging
from datetime import datetime
from collections import defaultdict, deque

from PIL import Image, ImageDraw, ImageFont

from flask import Flask, render_template, jsonify, request, Response

# 导入自定义模块
import config
from tracker import DeepSortTracker

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ============================================================
# Flask 应用
# ============================================================
app = Flask(__name__)

# ============================================================
# 全局状态（线程安全）
# ============================================================

class GlobalState:
    """全局共享状态，受锁保护"""

    def __init__(self):
        self.lock = threading.Lock()

        # 人流量计数
        self.in_count = 0
        self.out_count = 0
        self.current_occupancy = 0
        self.total_tracks = 0

        # 宠物告警
        self.pet_alert_count = 0
        self.last_pet_alert_time = 0
        self.pet_detected_this_frame = False

        # 告警队列（前端轮询消费）
        self.alert_queue = deque(maxlen=50)
        self.alert_seq = 0  # 自增序号，前端用来增量拉取

        # 系统状态
        self.is_running = True
        self.processing_fps = 0.0
        self.model_status = "未加载"
        self.error_message = ""
        self.video_source = config.CAMERA_SOURCE
        self.video_source_revision = 0

        # MJPEG 帧缓存（最新一帧的 JPEG 字节）
        self.latest_jpeg = None
        self.frame_lock = threading.Lock()

    def update_counts(self, in_delta=0, out_delta=0, tracks=0):
        with self.lock:
            self.in_count += in_delta
            self.out_count += out_delta
            self.current_occupancy = max(0, self.in_count - self.out_count)
            self.total_tracks = tracks

    def get_stats(self):
        with self.lock:
            return {
                'in_count': self.in_count,
                'out_count': self.out_count,
                'current_occupancy': self.current_occupancy,
                'total_tracks': self.total_tracks,
                'pet_alert_count': self.pet_alert_count,
                'processing_fps': round(self.processing_fps, 1),
                'model_status': self.model_status,
                'is_running': self.is_running,
                'error_message': self.error_message,
                'video_source': str(self.video_source),
            }

    def set_video_source(self, source):
        with self.lock:
            self.video_source = source
            self.video_source_revision += 1
            self.error_message = ""
        with self.frame_lock:
            self.latest_jpeg = None

    def get_video_source(self):
        with self.lock:
            return self.video_source, self.video_source_revision

    def set_jpeg(self, jpeg_bytes):
        """更新最新 JPEG 帧（MJPEG 流使用）"""
        with self.frame_lock:
            self.latest_jpeg = jpeg_bytes

    def get_jpeg(self):
        """获取最新 JPEG 帧"""
        with self.frame_lock:
            return self.latest_jpeg

    def trigger_pet_alert(self, pet_type, count):
        """尝试触发宠物告警。返回是否实际触发。"""
        with self.lock:
            now = time.time()
            if now - self.last_pet_alert_time >= config.ALERT_COOLDOWN:
                self.last_pet_alert_time = now
                self.pet_alert_count += 1
                self.pet_detected_this_frame = True
                self.alert_seq += 1
                alert = {
                    'id': self.alert_seq,
                    'message': config.ALERT_MESSAGE,
                    'pet_type': pet_type,
                    'count': count,
                    'timestamp': datetime.now().strftime('%H:%M:%S'),
                }
                self.alert_queue.append(alert)
                return True, alert
            return False, None

    def reset_pet_flag(self):
        with self.lock:
            self.pet_detected_this_frame = False

    def get_new_alerts(self, since_seq=0):
        """获取 since_seq 之后的告警（供前端轮询）"""
        with self.lock:
            if since_seq >= self.alert_seq:
                return [], self.alert_seq
            # 返回所有新增告警
            new_alerts = [a for a in self.alert_queue if a['id'] > since_seq]
            return new_alerts, self.alert_seq

    def reset_counts(self):
        with self.lock:
            self.in_count = 0
            self.out_count = 0
            self.current_occupancy = 0
            self.pet_alert_count = 0
            self.last_pet_alert_time = 0
            self.alert_queue.clear()
            self.alert_seq = 0


state = GlobalState()

# ---- PIL 中文字体（用于在 OpenCV 帧上绘制中文标签）----
_pil_font = None

def _get_chinese_font(size=24):
    """加载中文字体，失败返回 None"""
    global _pil_font
    if _pil_font is not None:
        try:
            return ImageFont.truetype(_pil_font, size)
        except Exception:
            return None
    for name in ('simhei.ttf', 'simsun.ttc', 'msyh.ttc', 'C:\\Windows\\Fonts\\simhei.ttf'):
        try:
            _pil_font = name
            return ImageFont.truetype(name, size)
        except Exception:
            _pil_font = None
    return None

# ============================================================
# YOLO 模型加载（三级回退）
# ============================================================

def load_yolo_models():
    """
    双模型策略:
      - best.pt: 训练好的自定义模型，检测猫 (class 0: 'cat')
      - yolov8n.pt: 通用模型，检测行人 (class 0) 和狗 (class 16)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics 未安装！请运行: pip install ultralytics")
        return None, None, "❌ ultralytics 未安装"

    pet_model = None
    person_model = None

    # ---- 加载自定义猫检测模型 (best.pt) ----
    custom_path = config.CUSTOM_MODEL_PATH
    if os.path.exists(custom_path) and os.path.getsize(custom_path) > 1024:
        try:
            logger.info(f"加载自定义猫检测模型: {custom_path}")
            pet_model = YOLO(custom_path)
            pet_model.to('cpu')
            logger.info(f"自定义猫检测模型加载成功！类别: {pet_model.names}")
        except Exception as e:
            logger.warning(f"自定义模型加载失败: {e}")

    # ---- 加载行人+狗检测模型 (yolov8n.pt) ----
    try:
        logger.info("加载 YOLOv8n 通用模型（行人+狗检测）...")
        person_model = YOLO(config.FALLBACK_MODEL_PATH)
        person_model.to('cpu')
        logger.info("YOLOv8n 加载成功！")
    except Exception as e:
        logger.error(f"YOLOv8n 加载失败: {e}")

    if pet_model is None and person_model is None:
        return None, None, "❌ 无可用模型"

    status = ""
    if pet_model is not None:
        status += f"✅ 猫检测: {os.path.basename(custom_path)}"
    if person_model is not None:
        if status:
            status += " | "
        status += "⚠️ 行人+狗检测: yolov8n.pt"

    return person_model, pet_model, status


# ============================================================
# 辅助函数
# ============================================================

def _calc_iou(box_a, box_b):
    """计算两个框的 IoU（Intersection over Union）。
    box 格式: [x1, y1, x2, y2, ...]"""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0


def _filter_pet_overlap(pet_dets, person_dets):
    """剔除与行人框重叠的宠物检测（人优先，防止把人误检为宠物）。"""
    if len(person_dets) == 0:
        return pet_dets
    return [p for p in pet_dets
            if not any(_calc_iou(p, person) > 0.3 for person in person_dets)]


# ============================================================
# 视频处理管线
# ============================================================

def merge_pet_detections(detections, iou_threshold=0.6):
    """Suppress duplicate boxes produced by the two independent detectors."""
    kept = []
    for detection in sorted(detections, key=lambda item: item[4], reverse=True):
        if any(detection[5] == other[5] and _calc_iou(detection, other) > iou_threshold for other in kept):
            continue
        kept.append(detection)
    return kept


class VideoProcessor:
    """
    后台视频处理线程。
    管线: 帧捕获 → YOLO检测 → DeepSORT追踪 → 越线计数 → 宠物告警
    """

    def __init__(self, person_model, pet_model):
        self.stop_event = threading.Event()
        self.person_model = person_model
        self.pet_model = pet_model

        self.tracker = DeepSortTracker(
            max_age=config.MAX_AGE,
            n_init=config.N_INIT,
            max_iou_distance=config.MAX_IOU_DISTANCE
        )

        self.line_y = None
        self.crossed_ids = defaultdict(set)
        self.frame_times = []
        self.pet_consecutive_frames = 0
        logger.info("VideoProcessor 初始化完成")

    def process_frame(self, frame):
        """处理单帧：检测→追踪→计数→告警"""
        h, w = frame.shape[:2]
        self.line_y = int(h * config.LINE_POSITION)

        # ---- 阶段1: YOLO 检测 ----
        person_detections = []
        pet_detections = []

        if self.person_model is not None:
            try:
                results = self.person_model(frame, verbose=False)
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        xyxy = box.xyxy[0].cpu().numpy()

                        if cls_id in config.PERSON_CLASSES and conf >= config.PERSON_CONFIDENCE:
                            person_detections.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf])

                        if cls_id in config.PET_CLASSES and conf >= config.PET_CONFIDENCE:
                            label = "cat" if cls_id in config.CAT_CLASSES else "dog"
                            pet_detections.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, label])
            except Exception as e:
                logger.error(f"YOLO 通用模型检测出错: {e}")

        # 额外：使用自定义 best.pt 模型专门检测猫（仅取 class 0 = 猫）
        if self.pet_model is not None:
            try:
                results = self.pet_model(frame, verbose=False)
                for result in results:
                    boxes = result.boxes
                    if boxes is None:
                        continue
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        # best.pt 只用于检测猫（class 0），忽略其他类别
                        if conf >= 0.55 and cls_id == 0:
                            xyxy = box.xyxy[0].cpu().numpy()
                            pet_detections.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, "cat"])
            except Exception as e:
                logger.error(f"自定义宠物模型检测出错: {e}")

        # ---- 去重：宠物框与行人框重叠时，按人优先，剔除误检 ----
        pet_detections = _filter_pet_overlap(pet_detections, person_detections)
        pet_detections = merge_pet_detections(pet_detections)

        # ---- 阶段2: DeepSORT 追踪 ----
        tracked_results = []
        if len(person_detections) > 0:
            try:
                tracked_results = self.tracker.update(person_detections)
            except Exception as e:
                logger.error(f"追踪器出错: {e}")

        # ---- 阶段3: 越线计数 ----
        in_delta, out_delta = 0, 0
        for track_result in tracked_results:
            track_id = track_result['id']
            center = track_result['center']
            history = track_result['history']

            if len(history) < 2:
                continue

            curr_cy = center[1]
            prev_cy = history[-2][1]

            if self.line_y is not None:
                if prev_cy < self.line_y and curr_cy >= self.line_y:
                    if 'in' not in self.crossed_ids[track_id]:
                        in_delta += 1
                        self.crossed_ids[track_id].add('in')
                elif prev_cy >= self.line_y and curr_cy < self.line_y:
                    if 'out' not in self.crossed_ids[track_id]:
                        out_delta += 1
                        self.crossed_ids[track_id].add('out')

        state.update_counts(in_delta=in_delta, out_delta=out_delta,
                           tracks=len(tracked_results))

        # ---- 阶段4: 宠物告警 ----
        alert_info = None
        if len(pet_detections) > 0:
            self.pet_consecutive_frames += 1
            if self.pet_consecutive_frames >= 2:
                pet_types = set(d[5] for d in pet_detections)
                pet_str = "和".join({"cat": "猫", "dog": "狗"}.get(item, item) for item in sorted(pet_types))
                triggered, alert_info = state.trigger_pet_alert(pet_str, len(pet_detections))
                if triggered:
                    logger.info(f"🚨 宠物告警: 检测到 {pet_str}!")
        else:
            self.pet_consecutive_frames = 0

        state.reset_pet_flag()
        if alert_info is not None:
            state.pet_detected_this_frame = True

        # ---- 阶段5: 帧标注 ----
        annotated_frame = self._draw_annotations(
            frame, tracked_results, pet_detections, person_detections)

        return annotated_frame

    def _draw_annotations(self, frame, tracked_results, pet_detections, person_detections):
        """可视化标注"""
        # 虚拟计数线（已在画面中隐藏，计数逻辑不变）
        # if self.line_y is not None:
        #     h, w = frame.shape[:2]
        #     dash_len = 40
        #     for x in range(0, w, dash_len * 2):
        #         x2 = min(x + dash_len, w)
        #         cv2.line(frame, (x, self.line_y), (x2, self.line_y), (0, 255, 255), 2)
        #     cv2.putText(frame, "▼ IN (进店)", (10, self.line_y - 10),
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        #     cv2.putText(frame, "▲ OUT (出店)", (10, self.line_y + 25),
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 行人追踪框
        for track in tracked_results:
            bbox = track['bbox']
            track_id = track['id']
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"people:{track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if 'history' in track:
                for pt in track['history'][-20:]:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)

        # 猫狗检测框（红色粗框）— PIL 渲染标签
        for det in pet_detections:
            x1, y1, x2, y2 = map(int, det[:4])
            conf = det[4]
            class_name = det[5]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            label = f"{class_name} {conf:.2f}"
            font = _get_chinese_font(18)
            if font is not None:
                # PIL 绘制标签
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                label_y = max(42, y1 - th - 10)
                label_bg = (x1, label_y, min(frame.shape[1], x1 + tw + 10), label_y + th + 10)
                draw.rectangle(label_bg, fill=(255, 0, 0))
                draw.text((x1 + 5, label_y + 3), label, font=font, fill=(255, 255, 255))
                frame[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            else:
                fallback = f"⚠ pet {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(fallback, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), (0, 0, 255), -1)
                cv2.putText(frame, fallback, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 顶部状态栏
        h, w = frame.shape[:2]
        stats = state.get_stats()
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        status_text = (
            f"IN:{stats['in_count']} | OUT:{stats['out_count']} | "
            f"Inside:{stats['current_occupancy']} | "
            f"Tracks:{stats['total_tracks']} | "
            f"FPS:{stats['processing_fps']}"
        )
        cv2.putText(frame, status_text, (10, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if state.pet_detected_this_frame:
            cv2.putText(frame, "PET ALERT", (w - 200, 28),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return frame

    def run(self):
        """Keep the worker alive while paused and reopen changed video sources."""
        cap = None
        opened_revision = -1
        self.frame_times = []
        target_frame_time = 1.0 / config.TARGET_FPS
        try:
            while not self.stop_event.is_set():
                source, revision = state.get_video_source()
                if revision != opened_revision or cap is None:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(source)
                    opened_revision = revision
                    if not cap.isOpened():
                        state.error_message = f"无法打开视频源: {source}"
                        cap.release()
                        cap = None
                        self.stop_event.wait(1.0)
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
                    state.error_message = ""
                    self.tracker = DeepSortTracker(
                        max_age=config.MAX_AGE, n_init=config.N_INIT,
                        max_iou_distance=config.MAX_IOU_DISTANCE,
                    )
                    self.crossed_ids.clear()
                if not state.is_running:
                    self.stop_event.wait(0.05)
                    continue
                loop_start = time.time()
                ret, frame = cap.read()
                if not ret or frame is None:
                    # Reopen videos at EOF and retry temporarily unavailable cameras.
                    cap.release()
                    cap = None
                    self.stop_event.wait(0.1)
                    continue
                if frame.shape[:2] != (config.FRAME_HEIGHT, config.FRAME_WIDTH):
                    frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
                annotated = self.process_frame(frame)
                encoded, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if encoded:
                    state.set_jpeg(jpeg.tobytes())
                process_time = time.time() - loop_start
                self.frame_times.append(process_time)
                self.frame_times = self.frame_times[-30:]
                avg_time = float(np.mean(self.frame_times))
                state.processing_fps = 1.0 / avg_time if avg_time > 0 else 0
                self.stop_event.wait(max(0, target_frame_time - process_time))
        finally:
            if cap is not None:
                cap.release()
            logger.info("视频处理线程已退出")


# ============================================================
# Flask 路由
# ============================================================

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')


@app.route('/api/stats')
def api_stats():
    """获取统计数据 (JSON)"""
    return jsonify(state.get_stats())


@app.route('/api/alerts')
def api_alerts():
    """
    增量获取告警 (JSON)。
    前端传入 ?since=N 参数，只返回 N 之后的新告警。
    """
    since = request.args.get('since', 0, type=int)
    alerts, current_seq = state.get_new_alerts(since)
    return jsonify({
        'alerts': alerts,
        'seq': current_seq,
    })


@app.route('/api/source', methods=['POST'])
def api_source():
    """Queue a camera index or an existing local video/image path for the worker."""
    payload = request.get_json(silent=True) or {}
    source = payload.get('source')
    if isinstance(source, bool) or not isinstance(source, (int, str)):
        return jsonify({'ok': False, 'message': '请选择摄像头或本地视频文件'}), 400
    if isinstance(source, str):
        source = source.strip()
        if source.isdigit():
            source = int(source)
        elif not source or not Path(source).is_file():
            return jsonify({'ok': False, 'message': '本地视频文件不存在'}), 400
    if isinstance(source, int) and source < 0:
        return jsonify({'ok': False, 'message': '摄像头索引不能为负数'}), 400
    state.set_video_source(source)
    return jsonify({'ok': True, 'source': str(source), 'message': '已提交视频源切换'})


@app.route('/api/control', methods=['POST'])
def api_control():
    """
    控制指令 (POST JSON)。
    {"command": "reset_counts" | "stop" | "start"}
    """
    data = request.get_json() or {}
    command = data.get('command', '')

    if command == 'reset_counts':
        state.reset_counts()
        if processor:
            processor.tracker = DeepSortTracker(
                max_age=config.MAX_AGE,
                n_init=config.N_INIT,
                max_iou_distance=config.MAX_IOU_DISTANCE
            )
            processor.crossed_ids.clear()
        logger.info("计数已重置")
        return jsonify({'ok': True, 'message': '计数已重置'})

    elif command == 'stop':
        state.is_running = False
        logger.info("视频处理已暂停")
        return jsonify({'ok': True, 'message': '已暂停'})

    elif command == 'start':
        state.is_running = True
        logger.info("视频处理已恢复")
        return jsonify({'ok': True, 'message': '已恢复'})

    else:
        return jsonify({'ok': False, 'message': f'未知命令: {command}'}), 400


@app.route('/video_feed')
def video_feed():
    """
    MJPEG 视频流。

    原理:
      HTTP 响应 Content-Type: multipart/x-mixed-replace; boundary=frame
      浏览器会持续读取并逐帧替换 <img> 标签的内容，
      实现无需 WebSocket 的实时视频播放。
    """
    def generate():
        while True:
            jpeg = state.get_jpeg()
            if jpeg is None:
                # 还没有帧，发送一个占位
                time.sleep(0.1)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
            # 控制帧率
            time.sleep(config.FRAME_EMIT_INTERVAL)

    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ============================================================
# 全局处理器引用
# ============================================================

processor = None
processor_thread = None


def start_processor_thread():
    """启动视频处理后台线程"""
    global processor, processor_thread

    if processor_thread is not None and processor_thread.is_alive():
        if processor is not None:
            processor.stop_event.set()
        processor_thread.join(timeout=5.0)
        if processor_thread.is_alive():
            raise RuntimeError("Previous video worker has not stopped")

    processor = VideoProcessor(person_model, pet_model)
    processor_thread = threading.Thread(target=processor.run, daemon=True)
    processor_thread.start()
    logger.info("视频处理线程已启动")


# ============================================================
# 程序入口
# ============================================================

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='YOLOv8 pet access monitoring')
    parser.add_argument('--source', help='Camera index or local video/image path')
    args = parser.parse_args()
    if args.source is not None:
        state.set_video_source(int(args.source) if args.source.isdigit() else args.source)

    print("=" * 60)
    print("   餐厅智能门禁监控系统")
    print("   基于 DeepSORT 行人追踪 + 宠物检测告警")
    print("=" * 60)

    # 加载模型
    person_model, pet_model, model_status = load_yolo_models()
    state.model_status = model_status
    logger.info(f"模型状态: {model_status}")

    # 启动处理线程
    start_processor_thread()

    # 启动服务器
    print(f"\n  服务地址: http://localhost:{config.FLASK_PORT}")
    print(f"  视频流:   http://localhost:{config.FLASK_PORT}/video_feed")
    print(f"  视频源:   {state.video_source}")
    print(f"  模型:     {model_status}")
    print(f"\n按 Ctrl+C 停止\n")

    try:
        app.run(
            host=config.FLASK_HOST,
            port=config.FLASK_PORT,
            debug=config.FLASK_DEBUG,
            threaded=True,
        )
    except KeyboardInterrupt:
        logger.info("服务器已停止")
        state.is_running = False

    finally:
        if processor is not None:
            processor.stop_event.set()
