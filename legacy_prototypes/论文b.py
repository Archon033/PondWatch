import cv2
import numpy as np
import time
from collections import deque
from sklearn.svm import SVC
from sklearn.cluster import KMeans

class AeratorExpertSystem:
    def __init__(self):
        # === 论文 3.2.3: RF-KLT 参数 ===
        self.roi_pts = None
        self.ref_frame_gray = None    # 固定参考帧 (I0)
        self.ref_corners = None       # 参考帧中的角点 (u)
        self.lk_params = dict(        # Lucas-Kanade 光流参数
            winSize=(15, 15),
            maxLevel=4,               # 论文提到使用 4 层金字塔 [Source: 427]
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.feature_params = dict(   # Shi-Tomasi 角点检测参数
            maxCorners=20,            # 提取强角点
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )

        # === 论文 3.2.3: EWMA 参数 ===
        self.ewma_val = 0.0
        self.alpha = 0.1              # 平滑系数，论文建议 2/(FPS+1)

        # === 论文 3.3: SVM 分类器 ===
        self.svm = None
        self.calibration_data = []    # 用于校准的数据队列
        self.is_calibrating = False
        self.state_label = "UNKNOWN"
        
        # 状态控制
        self.mode = "SETUP"           # SETUP -> READY -> CALIBRATING -> MONITORING

    def smart_resize(self, img, max_width=1000):
        h, w = img.shape[:2]
        scale = max_width / w if w > max_width else 1.0
        return cv2.resize(img, (0, 0), fx=scale, fy=scale), scale

    def select_roi(self, frame):
        """交互式 ROI 选择 (保留原代码逻辑)"""
        display, scale = self.smart_resize(frame)
        pts = []

        def mouse_handler(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()

        cv2.namedWindow("Select ROI")
        cv2.setMouseCallback("Select ROI", mouse_handler)
        print("[Step 1] 请框选增氧机区域 (左键选点, 右键撤销, Enter 确认)")

        while True:
            temp = display.copy()
            if len(pts) > 0:
                cv2.polylines(temp, [np.array(pts)], False, (0, 255, 0), 2)
                for pt in pts: cv2.circle(temp, pt, 3, (0, 0, 255), -1)
            cv2.imshow("Select ROI", temp)
            if cv2.waitKey(20) & 0xFF in [13, 32] and len(pts) >= 3: break
        
        cv2.destroyWindow("Select ROI")
        return np.array(pts) // scale

    def get_roi_image(self, frame_gray):
        """根据 ROI 提取灰度图区域"""
        mask = np.zeros_like(frame_gray)
        cv2.fillPoly(mask, [self.roi_pts.astype(np.int32)], 255)
        return cv2.bitwise_and(frame_gray, frame_gray, mask=mask)

    def set_reference_frame(self, frame_gray):
        """
        论文 3.2.3: 设置固定参考帧 (Fixed Reference Frame)
        论文指出参考帧应当是增氧机'关闭'状态下的图像
        """
        # 仅在 ROI 区域寻找角点
        mask_roi = np.zeros_like(frame_gray)
        cv2.fillPoly(mask_roi, [self.roi_pts.astype(np.int32)], 255)
        
        # Shi-Tomasi 角点检测 [Source: 252]
        p0 = cv2.goodFeaturesToTrack(frame_gray, mask=mask_roi, **self.feature_params)
        
        if p0 is not None:
            # 论文建议取特征值最大的前 5 个角点 [Source: 291]
            # cv2.goodFeaturesToTrack 已经按质量排序返回了
            self.ref_corners = p0[:5] 
            self.ref_frame_gray = frame_gray.copy()
            print(f"[Info] 参考帧已设定，追踪 {len(self.ref_corners)} 个特征点")
            return True
        else:
            print("[Error] ROI区域内未检测到角点，请调整区域")
            return False

    def calculate_rf_klt(self, curr_frame_gray):
        """
        论文核心算法: 计算 RF-KLT 距离特征
        """
        if self.ref_corners is None or self.ref_frame_gray is None:
            return 0.0, None

        # 计算光流：从 参考帧 -> 当前帧 [Source: 231]
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.ref_frame_gray, curr_frame_gray, 
                                               self.ref_corners, None, **self.lk_params)

        # 筛选匹配成功的点
        good_new = p1[st == 1]
        good_old = self.ref_corners[st == 1]

        dist_sum = 0
        count = 0
        
        # 计算曼哈顿距离 (Manhattan Distance) [Source: 268, 289]
        # Dist = |x1 - x0| + |y1 - y0|
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = new.ravel()
            c, d = old.ravel()
            manhattan_dist = abs(a - c) + abs(b - d)
            dist_sum += manhattan_dist
            count += 1

        # 平均距离特征
        avg_dist = dist_sum / count if count > 0 else 0
        
        return avg_dist, good_new

    def update_ewma(self, new_val):
        """
        论文 3.2.3: EWMA (Exponentially Weighted Moving Average) 数据平滑
        """
        if self.ewma_val == 0:
            self.ewma_val = new_val
        else:
            self.ewma_val = self.alpha * new_val + (1 - self.alpha) * self.ewma_val
        return self.ewma_val

    def train_svm(self):
        """
        论文 3.3.2 & 3.3.3: 训练分类器
        """
        if len(self.calibration_data) < 50:
            print("[Error] 数据不足，无法训练")
            return False

        X = np.array(self.calibration_data).reshape(-1, 1)
        
        # K-Means 聚类 [Source: 351]
        kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X)
        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        # 确定哪个簇是开启状态 (距离大的那个) [Source: 357]
        if centers[0] > centers[1]:
            svm_labels = np.where(labels == 0, 1, 0)
        else:
            svm_labels = labels

        # SVM 训练 [Source: 368]
        self.svm = SVC(kernel='linear', C=1.0)
        self.svm.fit(X, svm_labels)
        
        print(f"[Info] SVM 训练完成. Centers: {centers.flatten()}")
        return True

    def process_logic(self, frame):
        """
        封装后的单帧处理逻辑 (便于图片/视频模式复用)
        """
        display, scale = self.smart_resize(frame)
        gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
        
        # 缩放 ROI 以适应当前显示尺寸
        curr_roi_pts = (self.roi_pts * scale).astype(np.int32)
        
        # --- 核心逻辑处理 ---
        raw_dist = 0
        curr_points = None

        if self.mode in ["CALIBRATING", "MONITORING"] and self.ref_frame_gray is not None:
            # 1. 计算 RF-KLT 特征
            raw_dist, curr_points = self.calculate_rf_klt(gray)
            
            # 2. EWMA 平滑
            smooth_dist = self.update_ewma(raw_dist)

            # 3. 状态分支
            if self.mode == "CALIBRATING":
                self.calibration_data.append(smooth_dist)
                progress = len(self.calibration_data)
                cv2.putText(display, f"标定中: {progress}/200 帧", (10, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                if progress >= 200:
                    print("[步骤 4] 数据采集完毕，正在训练模型...")
                    if self.train_svm():
                        self.mode = "MONITORING"
                        print("[步骤 5] 进入监测模式")
                    else:
                        self.mode = "READY"
                        self.calibration_data = []

            elif self.mode == "MONITORING":
                # 4. SVM 预测
                if self.svm:
                    pred = self.svm.predict([[smooth_dist]])[0]
                    self.state_label = "运行中 (开)" if pred == 1 else "关闭 (关)"
        
        # --- 绘制 UI ---
        color = (0, 255, 0) if self.state_label.startswith("运行") else (0, 0, 255)
        cv2.polylines(display, [curr_roi_pts], True, color, 2)
        
        # 绘制光流轨迹 (可视化的关键)
        if curr_points is not None and self.ref_corners is not None:
            for new, old in zip(curr_points, self.ref_corners):
                a, b = new.ravel()
                c, d = old.ravel()
                cv2.line(display, (int(a), int(b)), (int(c), int(d)), (0, 255, 255), 2)
                cv2.circle(display, (int(a), int(b)), 3, (0, 0, 255), -1)

        # 信息面板
        cv2.rectangle(display, (0, 0), (400, 120), (0, 0, 0), -1)
        cv2.putText(display, f"模式: {self.mode}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        if self.mode == "MONITORING":
            cv2.putText(display, f"状态: {self.state_label}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, f"特征 (距离): {self.ewma_val:.2f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        else:
            cv2.putText(display, "按 'R' 键设置参考帧 (关闭状态)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(display, "按 'C' 键开始标定", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("专家系统", display)
        return gray # 返回灰度图用于按键处理中的参考帧设定

    def run(self, source):
        """
        参考 bubble.py 的稳健运行逻辑
        """
        is_image = str(source).lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        cap = None if is_image else cv2.VideoCapture(source)

        # === 模式 1: 静态图片 (调试用) ===
        if is_image:
            frame = cv2.imread(source)
            if frame is None: return print(f"[Error] Load failed: {source}")
            
            # 初始化
            self.roi_pts = self.select_roi(frame).astype(np.float32)
            self.mode = "READY"
            print("[Step 2] 确保增氧机处于【关闭】状态，按 'R' 键设定参考帧")
            
            while True:
                current_gray = self.process_logic(frame)
                
                # 按键处理
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'): break
                elif key == ord('r'):
                    if self.set_reference_frame(current_gray):
                        self.mode = "READY"
                        self.ewma_val = 0
                elif key == ord('c') and self.mode == "READY":
                    self.mode = "CALIBRATING"
                    self.calibration_data = []
            
            cv2.destroyAllWindows()
            return

        # === 模式 2: 视频流 (抗断线) ===
        while True:
            # 1. 尝试打开/重连
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    time.sleep(2) # 等待后重试
                    continue
            
            # 2. ROI 初始化 (仅在获得第一帧有效画面时触发)
            if self.roi_pts is None:
                ret, first_frame = cap.read()
                if ret:
                    self.roi_pts = self.select_roi(first_frame).astype(np.float32)
                    self.mode = "READY"
                    print("[Step 2] 确保增氧机处于【关闭】状态，按 'R' 键设定参考帧")
                else:
                    # 读不到帧可能流还没准备好
                    continue

            # 3. 读取帧
            ret, frame = cap.read()
            if not ret:
                print("[Warn] 信号中断，尝试重连...")
                time.sleep(0.5)
                continue # 跳过处理，触发下一次循环的重连检测

            # 4. 核心处理
            current_gray = self.process_logic(frame)
            
            # 5. 按键处理
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('r'):
                # 注意：这里需要确保 current_gray 是缩放后的，set_reference_frame 会处理
                if self.set_reference_frame(current_gray):
                    self.mode = "READY"
                    self.ewma_val = 0
                    print("[Info] 参考帧已重置")
            elif key == ord('c') and self.mode == "READY":
                self.mode = "CALIBRATING"
                self.calibration_data = []
                print("[Step 3] 开始采集数据... 请在接下来的几秒内切换增氧机开关状态")

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AeratorExpertSystem()
    # 替换为你的视频路径或流地址
    app.run("https://rtmp06open.ys7.com:9188/v3/openlive/GB4266093_1_1.flv?expire=1829807718&id=928315736971526144&t=3112c3fa03b0f3b0b49371e8e3723faa55b4cc003092c729325d868b7d08f664&ev=101&supportH265=1")