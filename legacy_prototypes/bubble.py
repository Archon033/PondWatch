import cv2
import numpy as np
import time
from collections import deque

class AeratorMonitor:
    def __init__(self):
        self.roi_pts = None

        # 存储最近 10 帧的 mask，用于做"与运算"（严防波光）
        self.history_masks = deque(maxlen=10)
        
        # === 参数设置 ===
        self.work_threshold = 0.02  # 判定阈值 (2%)
        self.threshold_step = 0.0025  # 调节步长 (0.25%)
        self.v_offset = 140          # 动态二值化亮度偏置
        self.max_width = 1200
        
        # 预处理优化：Gamma 矫正 LUT
        # Gamma < 1.0 暗部像素被显著压暗（水面、倒影），亮部像素基本保持，保留高光（水花）
        # Gamma > 1.0 暗部像素被提亮（水花、水花边缘），整体画面变亮，保留水面
        self.gamma = 0.2
        self.gamma_lut = self._generate_gamma_lut(self.gamma)
        print(f"[Init] Gamma LUT generated with gamma={self.gamma}")

    def _generate_gamma_lut(self, gamma):
        """生成 Gamma 矫正查找表 (提升性能)"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in np.arange(0, 256)]).astype("uint8")
        return table

    def update_gamma(self, step):
        """运行时动态调整 Gamma (需要重新生成 LUT)"""
        self.gamma = max(0.1, min(5.0, self.gamma + step))
        self.gamma_lut = self._generate_gamma_lut(self.gamma)
        print(f"[Set] Gamma updated -> {self.gamma:.2f}")

    def smart_resize(self, img):
        h, w = img.shape[:2]
        scale = self.max_width / w if w > self.max_width else 1.0
        return cv2.resize(img, (0, 0), fx=scale, fy=scale), scale

    def select_roi(self, frame):
        """交互式 ROI 选择"""
        display, scale = self.smart_resize(frame)
        pts = []
        

        def mouse_handler(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()

        cv2.namedWindow("Select ROI")
        cv2.setMouseCallback("Select ROI", mouse_handler)
        print("[Info] 左键选点，右键撤销，Enter 确认")

        while True:
            temp = display.copy()
            if len(pts) > 0:
                cv2.polylines(temp, [np.array(pts)], False, (0, 255, 0), 2)
                for pt in pts: cv2.circle(temp, pt, 3, (0, 0, 255), -1)
            
            cv2.imshow("Select ROI", temp)
            if cv2.waitKey(20) & 0xFF in [13, 32] and len(pts) >= 3: break 
        
        cv2.destroyWindow("Select ROI")
        return np.array(pts) // scale 

    def process_frame(self, frame):
        if self.roi_pts is None: return frame
        
        display, _ = self.smart_resize(frame)
        
        # 1. 裁剪 ROI
        curr_roi = (self.roi_pts * (display.shape[1] / frame.shape[1])).astype(np.int32)
        x, y, w, h = cv2.boundingRect(curr_roi)
        if w == 0 or h == 0: return display
        
        roi_img = display[y:y+h, x:x+w]
        
        # 生成 ROI Mask
        mask_poly = np.zeros(display.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_poly, [curr_roi], 255)
        roi_mask = mask_poly[y:y+h, x:x+w]

        # 2. 图像预处理
        # A. Gamma 矫正：使用预生成的 LUT 快速压暗水面
        gamma_img = cv2.LUT(roi_img, self.gamma_lut)
        
        # B. 中值滤波：专门吞噬高频波光噪点
        denoised = cv2.medianBlur(gamma_img, 5)
        
        # C. 转 HSV
        hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        
        # 3. 动态阈值计算 (基于处理后的 V 通道)
        avg_v = cv2.mean(v_channel, mask=roi_mask)[0]
        # 这里的 min 240 很重要，防止水太亮导致阈值溢出
        thresh_val = max(100, min(int(avg_v + self.v_offset), 240))
        
        # 4. 二值化
        _, current_mask = cv2.threshold(v_channel, thresh_val, 255, cv2.THRESH_BINARY)
        
        # 5. === 多帧与运算 (Strict AND) ===
        self.history_masks.append(current_mask)
        
        # 只有连续 N 帧在同一个位置都是白色，才保留
        stable_mask = self.history_masks[0]
        if len(self.history_masks) > 1:
            for m in list(self.history_masks)[1:]:
                stable_mask = cv2.bitwise_and(stable_mask, m)
        
        # 6. 形态学清理 (去除顽固噪点)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final_mask = cv2.morphologyEx(stable_mask, cv2.MORPH_OPEN, kernel)
        
        # 限制在多边形内
        final_mask = cv2.bitwise_and(final_mask, final_mask, mask=roi_mask)

        # 7. 计算结果
        white_px = cv2.countNonZero(final_mask)
        total_px = cv2.countNonZero(roi_mask)
        ratio = white_px / total_px if total_px > 0 else 0
        is_working = ratio > self.work_threshold

        # 8. 绘制 UI
        self.draw_ui(display, curr_roi, ratio, is_working, thresh_val)
        
        # 调试：可以取消注释看中间结果
        cv2.imshow("Debug: Gamma+Median", denoised)
        cv2.imshow("Debug: Final Mask", final_mask)
        
        return display

    def draw_ui(self, img, pts, ratio, is_working, dynamic_thresh):
        """绘制状态栏"""
        color = (0, 255, 0) if is_working else (0, 0, 255)
        cv2.polylines(img, [pts], True, color, 2)
        
        # 状态栏背景
        cv2.rectangle(img, (0, 0), (350, 110), (0, 0, 0), -1)
        
        cv2.putText(img, f"State: {'WORKING' if is_working else 'STOPPED'}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(img, f"Ratio: {ratio:.2%} | Target: {self.work_threshold:.2%}", (10, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"Gamma: {self.gamma:.1f} | Brightness: {dynamic_thresh}", (10, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(img, "Keys: W/S(Target) A/D(Gamma) Q(Quit)", (10, 95), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 进度条
        bar_x, bar_w = 10, 300
        cv2.rectangle(img, (bar_x, 100), (bar_x + bar_w, 108), (50, 50, 50), -1)
        r_len = int(min(ratio / 0.5, 1.0) * bar_w)
        t_len = int(min(self.work_threshold / 0.5, 1.0) * bar_w)
        cv2.rectangle(img, (bar_x, 100), (bar_x + r_len, 108), (255, 200, 0), -1)
        cv2.line(img, (bar_x + t_len, 98), (bar_x + t_len, 110), (0, 255, 255), 2)

    def run(self, source):
        """主循环"""
        is_image = str(source).lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        cap = None if is_image else cv2.VideoCapture(source)
        
        if is_image:
            frame = cv2.imread(source)
            if frame is None: return print(f"[Error] Load failed: {source}")
            self.roi_pts = self.select_roi(frame).astype(np.float32)
            self.history_masks.clear() 
            
            print("[Info] 图片模式 - 模拟运行中...")
            while True:
                res = self.process_frame(frame)
                cv2.imshow("Monitor", res)
                if self.handle_keys(): break
                time.sleep(0.03)
            cv2.destroyAllWindows()
            return

        while True:
            if not cap.isOpened():
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    time.sleep(2)
                    continue
            
            if self.roi_pts is None:
                ret, first = cap.read()
                if ret: 
                    self.roi_pts = self.select_roi(first).astype(np.float32)
                    self.history_masks.clear()
                else: 
                    continue

            ret, frame = cap.read()
            if not ret:
                print("[Warn] 信号中断...")
                time.sleep(0.5)
                continue

            res = self.process_frame(frame)
            cv2.imshow("Monitor", res)
            
            if self.handle_keys(): break
            
        cap.release()
        cv2.destroyAllWindows()

    def handle_keys(self):
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): return True
        # 阈值调整
        if key == ord('w'): self.work_threshold = min(1.0, self.work_threshold + self.threshold_step)
        if key == ord('s'): self.work_threshold = max(0.0, self.work_threshold - self.threshold_step)
        # Gamma 调整 (A/D 键)
        if key == ord('a'): self.update_gamma(-0.1) # 减小 Gamma
        if key == ord('d'): self.update_gamma(0.1)  # 增加 Gamma
        return False

if __name__ == "__main__":
    app = AeratorMonitor()

    # app.run("AAA.png")
    app.run("https://rtmp06open.ys7.com:9188/v3/openlive/GB4266093_1_1.flv?expire=1829807718&id=928315736971526144&t=3112c3fa03b0f3b0b49371e8e3723faa55b4cc003092c729325d868b7d08f664&ev=101&supportH265=1")