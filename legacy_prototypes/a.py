import cv2
import numpy as np
import time
from collections import deque
from sklearn.cluster import KMeans
from sklearn.svm import SVC

class PaperExpertSystem:
    def __init__(self):
        self.roi_pts = None
        self.max_width = 1000
        
        # === 论文核心模块变量 ===
        
        # 1. RF-KLT 模块 (Reference Frame KLT)
        self.ref_gray = None        # 固定参考帧 (灰度)
        self.p0 = None              # 参考帧中的强角点 (Shi-Tomasi)
        self.lk_params = dict(      # Lucas-Kanade 光流参数
            winSize=(15, 15),       # 论文 w=7, winSize = 2*w+1 
            maxLevel=4,             # 论文金字塔层数 4 
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # 2. EWMA 模块 (指数加权移动平均)
        # alpha = 2 / (s + 1), 假设 FPS=25, alpha ≈ 0.08 [cite: 305]
        self.alpha = 0.08  
        self.ewma_val = 0.0
        
        # 3. SVM 分类模块
        self.svm = SVC(kernel='linear', C=1.0) # 线性 SVM [cite: 368]
        self.is_trained = False
        self.cluster_centers = None
        
        # 数据收集缓冲 (用于 K-Means 自动标注)
        self.training_buffer = [] 
        self.collecting_data = True
        self.collection_frames = 150  # 收集 150 帧用于训练 (约 6-10秒)

    def smart_resize(self, img):
        h, w = img.shape[:2]
        scale = self.max_width / w if w > self.max_width else 1.0
        return cv2.resize(img, (0, 0), fx=scale, fy=scale), scale

    def select_roi(self, frame):
        """交互式 ROI 选择 (保留原代码逻辑)"""
        display, scale = self.smart_resize(frame)
        pts = []
        print("[Info] 请框选包含增氧机和水花的区域 (左键选点, 右键撤销, Enter确认)")
        
        def mouse_handler(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()

        cv2.namedWindow("Select ROI")
        cv2.setMouseCallback("Select ROI", mouse_handler)

        while True:
            temp = display.copy()
            if len(pts) > 0:
                cv2.polylines(temp, [np.array(pts)], False, (0, 255, 0), 2)
                for pt in pts: cv2.circle(temp, pt, 3, (0, 0, 255), -1)
            cv2.imshow("Select ROI", temp)
            if cv2.waitKey(20) & 0xFF in [13, 32] and len(pts) >= 3: break 
        
        cv2.destroyWindow("Select ROI")
        return np.array(pts) // scale 

    def init_rf_klt(self, frame, roi_mask):
        """
        初始化 RF-KLT 算法
        设定固定参考帧，并检测强角点
         "Shi-Tomas corner detection method is used to find the corners... in the fixed reference frame."
        """
        self.ref_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 仅在 ROI 区域内检测角点
        feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        self.p0 = cv2.goodFeaturesToTrack(self.ref_gray, mask=roi_mask, **feature_params)
        
        if self.p0 is None:
            print("[Error] ROI 内未检测到角点，请重新选择纹理丰富的区域！")
            return False
            
        print(f"[Init] RF-KLT 初始化完成，追踪 {len(self.p0)} 个角点")
        return True

    def calculate_feature(self, curr_frame):
        """
        计算运动特征
        1. 光流追踪当前帧角点
        2. 计算曼哈顿距离 (Manhattan Distance)
        3. EWMA 平滑
        """
        if self.ref_gray is None: return 0.0

        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        
        # 计算光流: 参考帧 -> 当前帧 [cite: 255]
        p1, st, err = cv2.calcOpticalFlowPyrLK(self.ref_gray, curr_gray, self.p0, None, **self.lk_params)
        
        # 筛选追踪成功的点
        if p1 is not None:
            good_new = p1[st == 1]
            good_old = self.p0[st == 1]
        
        if p1 is None or len(good_new) == 0:
            current_dist = 0
        else:
            # 计算曼哈顿距离 [cite: 268]
            # Dist = sum(|x1-x0| + |y1-y0|) / N
            diff = np.abs(good_new - good_old)
            manhattan_dist = np.sum(diff) / len(good_new)
            current_dist = manhattan_dist

        # EWMA 平滑 [cite: 299]
        # y_t = alpha * x_t + (1 - alpha) * y_t-1
        if self.ewma_val == 0:
            self.ewma_val = current_dist
        else:
            self.ewma_val = self.alpha * current_dist + (1 - self.alpha) * self.ewma_val
            
        return self.ewma_val, good_new if 'good_new' in locals() else None

    def auto_label_and_train(self):
        """
        论文核心：使用 K-Means 对无标签数据进行聚类，然后训练 SVM
        [cite: 308] "K-means clustering method (K=2) can accurately obtain the centroid of each class"
        [cite: 367] "SVM algorithm... is widely used in the data classification"
        """
        data = np.array(self.training_buffer).reshape(-1, 1)
        
        # 1. K-Means 聚类 (K=2)
        kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data)
        centers = kmeans.cluster_centers_
        labels = kmeans.labels_
        
        # 判定哪个簇是“工作状态” (特征值大的为工作状态) [cite: 350]
        # "One class dataset is closer to the origin point (Closed)... another is far (Open)"
        if centers[0] > centers[1]:
            work_label = 0
            stop_label = 1
            work_center = centers[0][0]
            stop_center = centers[1][0]
        else:
            work_label = 1
            stop_label = 0
            work_center = centers[1][0]
            stop_center = centers[0][0]

        print(f"[Train] 聚类完成。停止中心: {stop_center:.2f}, 工作中心: {work_center:.2f}")
        
        # 简单的安全检查：如果两个中心太近，说明数据并没有包含开关两种状态
        if abs(work_center - stop_center) < 1.0:
            print("[Warn] 数据差异过小 (可能只录制了一种状态)。模型可能不准确。")

        # 重新映射标签：1=Working, 0=Stopped
        final_labels = np.zeros_like(labels)
        final_labels[labels == work_label] = 1
        
        # 2. 训练 SVM
        self.svm.fit(data, final_labels)
        self.is_trained = True
        print("[Train] SVM 分类器训练完成")

    def process_frame(self, frame):
        if self.roi_pts is None: return frame
        
        display, scale = self.smart_resize(frame)
        
        # 生成 ROI Mask
        mask = np.zeros(display.shape[:2], dtype=np.uint8)
        roi_scaled = (self.roi_pts * (display.shape[1] / frame.shape[1])).astype(np.int32)
        cv2.fillPoly(mask, [roi_scaled], 255)

        # 初始化 RF-KLT (仅第一帧执行)
        if self.ref_gray is None:
            if not self.init_rf_klt(display, mask):
                return display # 初始化失败

        # 计算特征
        dist_feature, tracked_pts = self.calculate_feature(display)

        # 绘制 UI 和处理逻辑
        state_text = "INIT"
        color = (200, 200, 200)

        if self.collecting_data:
            # 阶段 1: 数据收集与自学习
            self.training_buffer.append(dist_feature)
            progress = len(self.training_buffer) / self.collection_frames
            state_text = f"LEARNING {progress:.0%}"
            color = (0, 255, 255)
            
            if len(self.training_buffer) >= self.collection_frames:
                self.auto_label_and_train()
                self.collecting_data = False
        
        elif self.is_trained:
            # 阶段 2: 实时 SVM 预测
            # [cite: 371] "If the class label is one, it indicates that the aerator is currently in the working state"
            pred = self.svm.predict([[dist_feature]])[0]
            is_working = (pred == 1)
            state_text = "WORKING" if is_working else "STOPPED"
            color = (0, 255, 0) if is_working else (0, 0, 255)

        # === 绘制可视化 ===
        cv2.polylines(display, [roi_scaled], True, color, 2)
        
        # 绘制光流轨迹 (绿色点)
        if tracked_pts is not None:
            for pt in tracked_pts:
                a, b = pt.ravel()
                cv2.circle(display, (int(a), int(b)), 2, (0, 255, 0), -1)

        # 信息面板
        cv2.rectangle(display, (0, 0), (300, 80), (0, 0, 0), -1)
        cv2.putText(display, f"State: {state_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(display, f"Feature (EWMA): {dist_feature:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return display

    def run(self, source):
        # ... (与原代码类似的视频读取逻辑) ...
        is_image = str(source).lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        cap = None if is_image else cv2.VideoCapture(source)
        
        # 若是视频流，等待流稳定
        if not is_image and not cap.isOpened():
             time.sleep(2)

        while True:
            if is_image:
                frame = cv2.imread(source)
                if frame is None: break
            else:
                ret, frame = cap.read()
                if not ret: break # 循环或退出

            # 第一帧选择 ROI
            if self.roi_pts is None:
                self.roi_pts = self.select_roi(frame).astype(np.float32)
                # 重新读取第一帧以免错过数据
                if not is_image:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            res = self.process_frame(frame)
            cv2.imshow("Paper Expert System", res)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'): break
            # 按 'r' 重置参考帧和模型
            if key == ord('r'):
                self.ref_gray = None
                self.training_buffer = []
                self.collecting_data = True
                self.is_trained = False
                print("[Info] 系统重置，重新学习...")

        if cap: cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = PaperExpertSystem()
    # 替换为您的视频路径或流地址
    # 注意：为了让自动学习生效，视频最好包含一段开启或关闭的变化过程，或者保持单一状态让聚类检测
    video_path = "https://rtmp06open.ys7.com:9188/v3/openlive/GB4266093_1_1.flv?expire=1829807718&id=928315736971526144&t=3112c3fa03b0f3b0b49371e8e3723faa55b4cc003092c729325d868b7d08f664&ev=101&supportH265=1"
    # image_path = "AAA.png"
    app.run(video_path)