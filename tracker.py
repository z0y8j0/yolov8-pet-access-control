"""
DeepSORT 多目标追踪器 — 自实现版本
============================================
针对答辩设计，每个核心算法均附带中文注释和数学公式说明。

组件清单:
  1. KalmanFilter — 8状态卡尔曼滤波器，用于运动预测
  2. Track        — 单个跟踪对象，管理生命周期
  3. DeepSortTracker — 多目标追踪器，协调匹配级联

参考论文:
  Wojke, N., Bewley, A., Paulus, D. (2017)
  "Simple Online and Realtime Tracking with a Deep Association Metric"
  IEEE International Conference on Image Processing (ICIP)

数学基础:
  - 卡尔曼滤波: 对线性高斯系统的递归最优状态估计
  - 匈牙利算法: 二分图最小权匹配，O(n³)
  - 马氏距离: 考虑协方差的标准距离度量
  - 卡方分布: 用于门控阈值的统计学依据
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


# ============================================================
#  第一部分: 卡尔曼滤波器 (Kalman Filter)
# ============================================================

class KalmanFilter:
    """
    8 状态卡尔曼滤波器，用于行人边界框的运动预测。

    状态向量 x (8维):
        [cx, cy, a, h, vx, vy, va, vh]
         cx, cy : 边界框中心坐标 (像素)
         a      : 宽高比 = width / height (无量纲)
         h      : 边界框高度 (像素)
         vx, vy : 中心坐标的变化速度 (像素/帧)
         va, vh : 宽高比和高度的变化速度

    观测向量 z (4维):
        [cx, cy, a, h]  — 由 YOLO 检测器提供的测量值

    系统模型 (匀速运动假设):
        状态转移方程:  x_k = F · x_{k-1} + w_k    (w_k ~ N(0, Q))
        观测方程:      z_k = H · x_k + v_k        (v_k ~ N(0, R))

    核心公式 (在每个方法中标注):
        预测阶段:
            x' = F · x                 (先验状态估计)
            P' = F · P · F^T + Q       (先验协方差估计)

        更新阶段:
            y  = z - H · x'            (观测残差 / 创新)
            S  = H · P' · H^T + R      (创新协方差矩阵)
            K  = P' · H^T · S^(-1)     (卡尔曼增益)
            x  = x' + K · y            (后验状态估计)
            P  = (I - K · H) · P'      (后验协方差估计)
    """

    def __init__(self):
        """
        初始化卡尔曼滤波器矩阵。

        矩阵维度:
            F (8x8) — 状态转移矩阵
            H (4x8) — 观测矩阵
            Q (8x8) — 过程噪声协方差
            R (4x4) — 观测噪声协方差
            P (8x8) — 估计误差协方差 (动态更新)
            I (8x8) — 单位矩阵 (用于增量计算)
        """
        self.ndim = 8          # 状态维度
        self.mdim = 4          # 观测维度
        self.dt = 1.0          # 时间步长 (1帧)

        # ---------- 状态转移矩阵 F (8x8) ----------
        # 匀速运动模型: 位置 = 前一位置 + 速度×dt
        # 速度保持不变 (带过程噪声扰动)
        self.F = np.eye(self.ndim)
        for i in range(self.mdim):
            self.F[i, i + self.mdim] = self.dt

        # ---------- 观测矩阵 H (4x8) ----------
        # 只观测位置分量 (cx, cy, a, h)
        # 速度分量不可直接观测，通过滤波间接估计
        self.H = np.zeros((self.mdim, self.ndim))
        for i in range(self.mdim):
            self.H[i, i] = 1.0

        # ---------- 过程噪声协方差 Q (8x8) ----------
        # 噪声强度: 位置 1e-2, 速度 1e-2
        # 物理意义: 行人运动并非严格的匀速运动，存在随机加速度
        self.Q = np.eye(self.ndim)
        self.Q[:self.mdim, :self.mdim] *= 0.01           # 位置噪声
        self.Q[self.mdim:, self.mdim:] *= 0.01           # 速度噪声

        # ---------- 观测噪声协方差 R (4x4) ----------
        # 噪声强度: 位置 1e-1, 宽高比和高 1e-2
        # 物理意义: YOLO 检测器存在测量误差，中心位置误差较大
        self.R = np.eye(self.mdim)
        self.R[0:2, 0:2] *= 0.1      # cx, cy 观测噪声较大
        self.R[2:4, 2:4] *= 0.01     # a, h 观测噪声较小

        # ---------- 估计误差协方差 P (8x8) ----------
        # 初始化为较大值，表示初始状态不确定性高
        # 经过多帧更新后会收敛到稳定的不确定度
        self.P = np.eye(self.ndim) * 10.0

        # ---------- 当前状态估计 x (8维) ----------
        self.x = np.zeros(self.ndim)

        # ---------- 辅助: 单位矩阵 I (8x8) ----------
        self.I = np.eye(self.ndim)

    def initiate(self, measurement):
        """
        用初始检测结果初始化滤波器状态。

        首次观测时，位置设为检测值，速度初始化为0。
        协方差设为大值，表示对速度估计的高度不确定性。

        参数:
            measurement: [cx, cy, a, h] 首次检测边界框的观测值
        """
        self.x[:self.mdim] = measurement   # 位置 = 观测值
        self.x[self.mdim:] = 0.0           # 速度 = 0 (尚未观测到运动)
        # P 保持初始的大值，等待后续观测修正

    def predict(self):
        """
        预测阶段: 根据上一帧的后验状态，预测当前帧的先验状态。

        公式:
            x = F · x         (先验状态估计)
            P = F · P · F^T + Q  (先验协方差估计)

        调用于每一帧所有轨迹，在 YOLO 检测完成后、数据关联之前。
        """
        # 状态预测: x_{k|k-1} = F · x_{k-1|k-1}
        self.x = self.F @ self.x

        # 协方差预测: P_{k|k-1} = F · P_{k-1|k-1} · F^T + Q
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, measurement):
        """
        更新阶段: 用 YOLO 检测结果修正预测的轨迹位置。

        公式:
            y = z - H · x         (1) 观测残差 (创新): 检测值与预测值的差
            S = H · P · H^T + R   (2) 创新协方差: 预测不确定度 + 观测噪声
            K = P · H^T · S^(-1)  (3) 卡尔曼增益: 预测与观测的权重分配
            x = x + K · y         (4) 后验状态: 最优加权融合
            P = (I - K · H) · P   (5) 后验协方差: 更新不确定度

        卡尔曼增益的直观解释:
            - 观测噪声大(R大) → K 小 → 更相信预测
            - 预测不确定度大(P大) → K 大 → 更相信观测

        参数:
            measurement: [cx, cy, a, h] YOLO 检测的边界框观测值

        返回:
            None (直接修改 self.x 和 self.P)
        """
        # (1) 观测残差 (创新)
        y = measurement - self.H @ self.x

        # (2) 创新协方差矩阵 S (4x4)
        S = self.H @ self.P @ self.H.T + self.R

        # (3) 卡尔曼增益 K (8x4)
        # K = P · H^T · S^(-1)
        # 使用 np.linalg.solve 比直接求逆更稳定高效
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # (4) 后验状态估计 (最优估计)
        self.x = self.x + K @ y

        # (5) 后验协方差估计 (Joseph 形式，保证对称正定)
        I_KH = self.I - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def gating_distance(self, measurement):
        """
        计算马氏距离 (Mahalanobis Distance)，用于匈牙利匹配的门控。

        马氏距离公式:
            D(x, y) = √[(x - y)^T · S^(-1) · (x - y)]

        其中 S = H · P · H^T + R 是创新协方差矩阵。

        马氏距离 vs 欧氏距离:
            欧氏距离: 各方向等权，不区分可靠/不可靠维度
            马氏距离: 除以协方差，可靠维度权重高，不可靠维度权重低
            马氏距离 = 1 表示偏离 1 个标准差（而非 1 个像素）

        门控阈值 9.4877:
            χ²(4) 分布的 95% 分位点 → 如果马氏距离 > 9.4877，
            我们有 95% 的置信度认为检测与轨迹不属于同一目标。

        参数:
            measurement: [cx, cy, a, h] 检测边界框

        返回:
            float: 马氏距离的平方 (省去开方，比较阈值时平方即可)
        """
        # 创新协方差 S = H·P·H^T + R
        S = self.H @ self.P @ self.H.T + self.R

        # 观测残差
        y = measurement - self.H @ self.x

        # 马氏距离的平方: y^T · S^(-1) · y
        try:
            mahalanobis_sq = y @ np.linalg.inv(S) @ y
        except np.linalg.LinAlgError:
            # S 可能接近奇异，使用伪逆
            mahalanobis_sq = y @ np.linalg.pinv(S) @ y

        return mahalanobis_sq

    def get_state(self):
        """
        获取当前后验状态中的位置分量 [cx, cy, a, h]。

        用于可视化：在视频帧上绘制跟踪框。
        """
        return self.x[:self.mdim].copy()


# ============================================================
#  第二部分: 轨迹对象 (Track)
# ============================================================

class Track:
    """
    单个跟踪对象，管理一条轨迹的完整生命周期。

    生命周期状态机:
        ┌──────────┐   n_init 帧连续匹配成功   ┌───────────┐
        │ Tentative │ ─────────────────────────► │ Confirmed │
        │ (未确认)  │                            │ (已确认)  │
        └─────┬─────┘                            └─────┬─────┘
              │ 任意帧失配                              │ time_since_update > max_age
              ▼                                        ▼
        ┌──────────┐                            ┌──────────┐
        │ Deleted  │◄───────────────────────────│ Deleted  │
        │ (已删除)  │                            │ (已删除)  │
        └──────────┘                            └──────────┘

    设计依据 (DeepSORT 论文):
        - n_init=3: 需要3帧连续观测才确认轨迹，过滤 YOLO 误检
        - max_age=30: 允许30帧遮挡后恢复跟踪，平衡鲁棒性与计算量
    """

    def __init__(self, detection, track_id, n_init=3, max_age=30):
        """
        初始化新轨迹。

        参数:
            detection: [x1, y1, x2, y2, confidence] 检测框
            track_id:  int, 全局唯一ID
            n_init:    int, 确认所需连续命中次数
            max_age:   int, 轨迹被删除前的最大失联帧数
        """
        self.track_id = track_id
        self.n_init = n_init
        self.max_age = max_age

        # 卡尔曼滤波器: 每个 Track 拥有独立的运动模型
        self.kf = KalmanFilter()
        # 从检测框转换为观测向量 [cx, cy, a, h]
        measurement = self._detection_to_measurement(detection)
        self.kf.initiate(measurement)

        # 生命周期状态
        self.state = "tentative"        # tentative | confirmed | deleted
        self.hits = 1                   # 连续匹配成功次数
        self.time_since_update = 0      # 距离上次匹配的帧数

        # 历史轨迹 (存最近 N 个质心位置，用于越线判断和可视化)
        self.history = [self._get_center(detection)]
        self.max_history = 30           # 最多保留 30 帧历史

        # 当前边界框 (用于可视化绘制)
        self.bbox = detection[:4].copy()

        # 越线标记 (防止同方向重复计数)
        self.crossed_direction = None   # 'in' | 'out' | None

    @staticmethod
    def _detection_to_measurement(detection):
        """
        将 YOLO 检测框 [x1, y1, x2, y2] 转换为观测向量 [cx, cy, a, h]。

        转换公式:
            cx = (x1 + x2) / 2          中心 x 坐标
            cy = (y1 + y2) / 2          中心 y 坐标
            w  = x2 - x1                 宽度
            h  = y2 - y1                 高度
            a  = w / h                   宽高比 (需防除零)
        """
        x1, y1, x2, y2 = detection[:4]
        w = max(x2 - x1, 1)              # 最小宽度 1px，防止除零
        h = max(y2 - y1, 1)              # 最小高度 1px
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        a = w / h
        return np.array([cx, cy, a, h])

    @staticmethod
    def _measurement_to_bbox(state):
        """
        将状态向量 [cx, cy, a, h] 转换回边界框 [x1, y1, x2, y2]。

        转换公式 (已知 a = w/h):
            w = a * h
            x1 = cx - w/2
            y1 = cy - h/2
            x2 = cx + w/2
            y2 = cy + h/2
        """
        cx, cy, a, h = state
        w = max(a * h, 1)
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return np.array([x1, y1, x2, y2])

    @staticmethod
    def _get_center(detection):
        """从检测框提取质心坐标 (cx, cy)。"""
        x1, y1, x2, y2 = detection[:4]
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    def predict(self):
        """
        调用卡尔曼滤波器预测当前帧位置。

        每次 YOLO 检测后、数据关联前调用。
        time_since_update 自增，用于匹配级联排序和过期判断。
        """
        self.kf.predict()
        self.time_since_update += 1

        # 用预测状态更新边界框
        state = self.kf.get_state()
        self.bbox = self._measurement_to_bbox(state)

    def update(self, detection):
        """
        用匹配到的检测结果更新轨迹。

        参数:
            detection: [x1, y1, x2, y2, confidence] 匹配到的检测框
        """
        measurement = self._detection_to_measurement(detection)
        self.kf.update(measurement)

        # 更新边界框和历史
        self.bbox = detection[:4].copy()
        center = self._get_center(detection)
        self.history.append(center)
        if len(self.history) > self.max_history:
            self.history.pop(0)

        # 更新生命周期状态
        self.hits += 1
        self.time_since_update = 0

        # 状态提升: Tentative → Confirmed
        if self.state == "tentative" and self.hits >= self.n_init:
            self.state = "confirmed"

    def is_confirmed(self):
        """轨迹是否已确认（可以用于计数和可视化）。"""
        return self.state == "confirmed"

    def is_deleted(self):
        """轨迹是否已被标记为删除。"""
        return self.state == "deleted"

    def mark_deleted(self):
        """将轨迹标记为删除。"""
        self.state = "deleted"

    def should_be_deleted(self):
        """
        判断是否应删除此轨迹。

        删除条件 (同时满足才删除):
            1. 失联时间超过 max_age → 目标可能已永久离开画面
            2. 轨迹已确认 → 未确认轨迹不会因失联被删

        注意: Tentative 轨迹不因失联被删，只有匹配失败时才被删。
        """
        return self.time_since_update > self.max_age and self.state == "confirmed"

    def get_center(self):
        """获取当前最新质心坐标 (cx, cy)。"""
        if len(self.history) > 0:
            return self.history[-1]
        return self._get_center(self.bbox)


# ============================================================
#  第三部分: 数据关联 (匈牙利匹配)
# ============================================================

def iou(bbox1, bbox2):
    """
    计算两个边界框的 IoU (Intersection over Union)。

    IoU = 交集面积 / 并集面积

    用于外观不可靠时的降级匹配策略 (IoU 匹配)。

    参数:
        bbox1, bbox2: [x1, y1, x2, y2] 格式的边界框

    返回:
        float: IoU 值 [0, 1]，1 表示完美重合
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    # 交集面积
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    # 各自面积
    area1 = max(0, (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]))
    area2 = max(0, (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]))

    # 并集面积
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def iou_cost_matrix(tracks, detections):
    """
    计算轨迹与检测之间的 IoU 代价矩阵。

    代价 = 1 - IoU (IoU 越大代价越小，匈牙利算法求最小代价匹配)

    参数:
        tracks:     Track 对象列表
        detections: np.array [[x1,y1,x2,y2,conf], ...]

    返回:
        np.array (N_tracks × N_detections): 代价矩阵
    """
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)))

    cost = np.zeros((len(tracks), len(detections)))
    for i, track in enumerate(tracks):
        for j, det in enumerate(detections):
            cost[i, j] = 1.0 - iou(track.bbox, det[:4])

    return cost


def mahalanobis_cost_matrix(tracks, detections):
    """
    计算轨迹与检测之间的马氏距离代价矩阵。

    代价 = 马氏距离的平方 (越小越可能属于同一目标)

    参数:
        tracks:     Track 对象列表
        detections: np.array [[x1,y1,x2,y2,conf], ...]

    返回:
        np.array (N_tracks × N_detections): 代价矩阵
    """
    if len(tracks) == 0 or len(detections) == 0:
        return np.zeros((len(tracks), len(detections)))

    cost = np.zeros((len(tracks), len(detections)))
    for i, track in enumerate(tracks):
        # 将检测框转为观测向量
        for j, det in enumerate(detections):
            measurement = Track._detection_to_measurement(det)
            cost[i, j] = track.kf.gating_distance(measurement)

    return cost


def associate_detections_to_tracks(tracks, detections,
                                   mahalanobis_threshold=9.4877,
                                   max_iou_distance=0.7):
    """
    使用匈牙利算法将检测框 (detections) 匹配到已有轨迹 (tracks)。

    这是 DeepSORT 数据关联的核心函数。

    算法流程:
        1. 计算马氏距离代价矩阵
        2. 门控过滤: 马氏距离 > 阈值 → 代价设为无穷大 (拒绝匹配)
        3. 调用匈牙利算法 (linear_sum_assignment) 求解最优匹配
        4. 分类返回: 匹配成功 / 未匹配检测 / 未匹配轨迹

    马氏距离门控阈值 9.4877:
        χ² 分布，自由度 = 4 (观测维度)，置信水平 95%
        这意味着: 正确的关联中，只有 5% 的马氏距离会超过 9.4877

    参数:
        tracks:               Track 对象列表
        detections:           np.array [[x1,y1,x2,y2,conf], ...]
        mahalanobis_threshold: 马氏距离门控阈值
        max_iou_distance:      IoU 匹配阈值 (降级匹配使用)

    返回:
        matches:               [(track_idx, detection_idx), ...]
        unmatched_tracks:      [track_idx, ...]
        unmatched_detections:  [detection_idx, ...]
    """
    if len(tracks) == 0:
        # 无轨迹 → 所有检测都是新的
        return [], [], list(range(len(detections)))

    if len(detections) == 0:
        # 无检测 → 所有轨迹都未匹配
        return [], list(range(len(tracks))), []

    # Step 1: 计算马氏距离代价矩阵
    cost = mahalanobis_cost_matrix(tracks, detections)

    # Step 2: 门控过滤
    # 马氏距离 > 阈值 → 设为无穷大，匈牙利算法不会选择这些配对
    cost[cost > mahalanobis_threshold] = np.inf

    # Step 3: 匈牙利算法求解
    # linear_sum_assignment 求解最小权匹配
    # 当代价为 inf 时，该配对不会被选择
    try:
        track_indices, detection_indices = linear_sum_assignment(cost)
    except ValueError:
        # 当所有代价为 inf 时，匈牙利算法可能报错
        return [], list(range(len(tracks))), list(range(len(detections)))

    # Step 4: 分类匹配结果
    matches = []
    unmatched_tracks = list(range(len(tracks)))
    unmatched_detections = list(range(len(detections)))

    for t_idx, d_idx in zip(track_indices, detection_indices):
        if cost[t_idx, d_idx] == np.inf:
            # 门控拒绝的匹配 → 不计入成功匹配
            continue
        matches.append((t_idx, d_idx))
        unmatched_tracks.remove(t_idx)
        unmatched_detections.remove(d_idx)

    return matches, unmatched_tracks, unmatched_detections


# ============================================================
#  第四部分: 多目标追踪器 (DeepSortTracker)
# ============================================================

class DeepSortTracker:
    """
    DeepSORT 多目标追踪器主类。

    每一帧调用 update() 方法，传入 YOLO 检测结果，返回带 ID 的追踪结果。

    匹配级联 (Matching Cascade) — DeepSORT 的核心创新之一:
        为什么需要级联?
            ─ 长期遮挡后，卡尔曼预测的不确定度 P 急剧膨胀
            ─ 马氏距离倾向于将这种高不确定度的轨迹与任意检测匹配
            ─ 级联优先匹配"新鲜"轨迹 (time_since_update 小)，
              避免它们被"陈旧"轨迹抢走检测

        级联流程:
            1. 分离已确认轨迹 → 按 time_since_update 分组
            2. 从 age=1 开始升序匹配 (最新的优先)
            3. 剩余未匹配检测与未确认轨迹做 IoU 匹配
            4. 仍剩余的检测 → 创建新轨迹 (Tentative)
            5. 仍剩余的轨迹 → time_since_update 自增
            6. 删除过期或失配的轨迹

    参数说明:
        max_age:  轨迹最大存活帧数 (默认30)
                  - 越大: 遮挡恢复能力强，但可能导致ID混淆
                  - 越小: ID更纯，但短暂遮挡就可能丢失目标
        n_init:   确认所需帧数 (默认3)
                  - 过滤 YOLO 误检: 需要连续3帧匹配才确认
        max_iou_distance: IoU 降级匹配阈值 (默认0.7)
    """

    def __init__(self, max_age=30, n_init=3, max_iou_distance=0.7):
        self.max_age = max_age
        self.n_init = n_init
        self.max_iou_distance = max_iou_distance
        self.mahalanobis_threshold = 9.4877  # χ²(4) 95% 置信区间

        self.tracks = []        # 活跃轨迹列表
        self.next_id = 0        # 自增 ID 分配器
        self.frame_count = 0    # 已处理帧数 (用于调试)

    def update(self, detections):
        """
        单帧更新入口: 接收 YOLO 检测结果，输出追踪结果。

        参数:
            detections: list of [x1, y1, x2, y2, confidence]
                        每个检测框 (x1,y1)左上角, (x2,y2)右下角

        返回:
            list of dict: 每个已确认轨迹的信息
                { 'id': track_id, 'bbox': [x1,y1,x2,y2], 'center': (cx,cy) }
        """
        self.frame_count += 1

        # ====== Step 1: 预测阶段 ======
        # 所有活跃轨迹调用卡尔曼预测
        for track in self.tracks:
            track.predict()

        # ====== Step 2: 匹配级联 (Confirmed Tracks) ======
        # 分离已确认和未确认轨迹
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
        tentative_tracks = [t for t in self.tracks if not t.is_confirmed()]

        # 按 time_since_update 分组 (级联匹配的关键)
        # age=1 的轨迹预测最准确，优先匹配
        unmatched_det_indices = list(range(len(detections)))
        matches = []

        if len(confirmed_tracks) > 0:
            # 找出需要级联的最大 age
            max_age_active = max(t.time_since_update for t in confirmed_tracks)
            max_age_active = min(max_age_active, self.max_age)

            # 从 age=1 到 max_age_active 逐级匹配
            for age in range(1, max_age_active + 1):
                # 选择当前 age 级别的轨迹
                age_tracks = [t for t in confirmed_tracks
                              if t.time_since_update == age]

                if len(age_tracks) == 0:
                    continue

                # 构建索引映射 (age_tracks → global tracks[] 中的位置)
                age_indices = [self.tracks.index(t) for t in age_tracks]

                # 只选择当前未匹配的检测
                current_dets = [detections[i] for i in unmatched_det_indices]

                # 匈牙利匹配
                if len(current_dets) > 0:
                    m, ut, ud = associate_detections_to_tracks(
                        age_tracks, current_dets,
                        self.mahalanobis_threshold, self.max_iou_distance
                    )

                    # 将局部索引映射回全局索引
                    for t_local, d_local in m:
                        t_global = age_indices[t_local]
                        d_global = unmatched_det_indices[d_local]
                        matches.append((t_global, d_global))

                    # 更新未匹配检测列表
                    unmatched_det_indices = [unmatched_det_indices[i] for i in ud]

        # ====== Step 3: IoU 降级匹配 (Tentative Tracks + 剩余检测) ======
        remaining_tracks = [self.tracks[i] for i in range(len(self.tracks))
                           if i not in [m[0] for m in matches]
                           and not self.tracks[i].is_deleted()]

        if len(remaining_tracks) > 0 and len(unmatched_det_indices) > 0:
            current_dets = [detections[i] for i in unmatched_det_indices]

            # 使用 IoU 代价矩阵 (不依赖卡尔曼预测，更鲁棒)
            cost = iou_cost_matrix(remaining_tracks, current_dets)
            # IoU 门控: 代价 > (1 - max_iou_distance) → 拒绝
            cost[cost > (1.0 - self.max_iou_distance)] = np.inf

            try:
                t_indices, d_indices = linear_sum_assignment(cost)
            except ValueError:
                t_indices, d_indices = [], []

            for t_local, d_local in zip(t_indices, d_indices):
                if cost[t_local, d_local] == np.inf:
                    continue
                t_global = self.tracks.index(remaining_tracks[t_local])
                d_global = unmatched_det_indices[d_local]
                matches.append((t_global, d_global))
                if d_global in unmatched_det_indices:
                    unmatched_det_indices.remove(d_global)

        # ====== Step 4: 更新匹配成功的轨迹 ======
        for t_idx, d_idx in matches:
            self.tracks[t_idx].update(detections[d_idx])

        # ====== Step 5: 创建新轨迹 (未匹配的检测) ======
        for d_idx in unmatched_det_indices:
            det = detections[d_idx]
            new_track = Track(det, self.next_id,
                             n_init=self.n_init, max_age=self.max_age)
            self.tracks.append(new_track)
            self.next_id += 1

        # ====== Step 6: 清理过期/失配轨迹 ======
        for track in self.tracks:
            if not track.is_confirmed() and track.time_since_update > 0:
                # 未确认轨迹失配 → 可能是误检，立即删除
                track.mark_deleted()
            elif track.should_be_deleted():
                # 已确认轨迹过期 → 目标离开画面
                track.mark_deleted()

        # 从活跃列表中移除已删除的轨迹
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # ====== Step 7: 构建输出结果 ======
        results = []
        for track in self.tracks:
            if track.is_confirmed():
                results.append({
                    'id': track.track_id,
                    'bbox': track.bbox,
                    'center': track.get_center(),
                    'history': track.history.copy(),
                    'crossed_direction': track.crossed_direction,
                })

        return results

    def get_track_by_id(self, track_id):
        """根据 ID 查找轨迹（用于越线计数后设置标记）。"""
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None