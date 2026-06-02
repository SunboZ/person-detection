"""
摄像头实时人物检测 + 手势控制鼠标程序

手势说明：
- 数字"1"手势（食指伸直，拇指及其他手指弯曲）：移动鼠标（相对移动）
- 握拳（所有手指弯曲）：拖动
- 食指+拇指捏合：单击
- 张开手掌：无操作（避免误触）
"""

import cv2
import sys
import time
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage
import pyautogui

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

# ==================== 配置区域 ====================

PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.5

VOICE_ALERT_ENABLED = False
ALERT_COOLDOWN = 5
ALERT_MESSAGE = "你有什么事吗？"

GESTURE_ENABLED = True
MOUSE_SPEED = 1.5

# 捏合检测阈值（拇指尖和食指尖的距离）
PINCH_THRESHOLD = 0.035

# 手势稳定帧数：连续检测到同一手势多少帧后才触发（防误触）
GESTURE_HOLD_FRAMES = 3

WINDOW_NAME = "Person Detection & Gesture Control"

# ==================== 配置结束 ====================


class HandGestureController:
    """手势控制器"""

    def __init__(self):
        model_path = self._get_model_path()

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

        self.screen_w, self.screen_h = pyautogui.size()

        self.is_dragging = False
        self.is_pinching = False
        self.pinch_cooldown = 0

        self.timestamp = 0

        # 手势稳定检测
        self.gesture_history = []  # 最近几帧的原始手势

        # 相对移动相关
        self.prev_finger_pos = None   # 上一帧食指坐标 (x, y)
        self.smooth_dx = 0.0          # EMA 平滑后的 dx
        self.smooth_dy = 0.0          # EMA 平滑后的 dy
        self.SMOOTH_ALPHA = 0.4       # EMA 系数，越大越灵敏
        self.PIXEL_SCALE = 3.0        # 摄像头像素 → 屏幕像素缩放

    def _get_model_path(self) -> str:
        import os
        model_path = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        return model_path

    def get_finger_state(self, landmarks) -> dict:
        """
        检测各手指状态（距离法，任意角度都能识别）
        返回: {"thumb": bool, "index": bool, "middle": bool, "ring": bool, "pinky": bool}
        True = 伸直, False = 弯曲
        """
        fingers = {}

        # 掌心参考点（手腕到中指根部的中点）
        wrist = landmarks[0]
        mid_mcp = landmarks[9]
        palm_cx = (wrist.x + mid_mcp.x) / 2
        palm_cy = (wrist.y + mid_mcp.y) / 2
        palm_size = np.sqrt((mid_mcp.x - wrist.x) ** 2 + (mid_mcp.y - wrist.y) ** 2)

        def tip_dist(lm):
            """指尖到掌心的距离"""
            return np.sqrt((lm.x - palm_cx) ** 2 + (lm.y - palm_cy) ** 2)

        # 食指：指尖到掌心距离 vs 指根到掌心距离
        fingers["index"] = tip_dist(landmarks[8]) > tip_dist(landmarks[5]) * 1.1

        # 中指、无名指、小指：同理
        fingers["middle"] = tip_dist(landmarks[12]) > tip_dist(landmarks[9]) * 1.1
        fingers["ring"] = tip_dist(landmarks[16]) > tip_dist(landmarks[13]) * 1.1
        fingers["pinky"] = tip_dist(landmarks[20]) > tip_dist(landmarks[17]) * 1.1

        # 拇指：指尖到中指根部的距离（弯曲时距离近，伸开时距离远）
        thumb_tip = landmarks[4]
        thumb_to_mid = np.sqrt(
            (thumb_tip.x - mid_mcp.x) ** 2 + (thumb_tip.y - mid_mcp.y) ** 2
        )
        fingers["thumb"] = thumb_to_mid > palm_size * 0.15

        return fingers

    def is_index_only(self, fingers: dict) -> bool:
        """数字"1"手势：食指伸出，其他三指弯曲（忽略拇指）"""
        return (
            fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        )

    def is_fist(self, fingers: dict) -> bool:
        """握拳：四指弯曲（忽略拇指）"""
        return (
            not fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        )

    def is_pinch(self, landmarks) -> bool:
        """捏合：拇指尖和食指尖靠近"""
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]

        distance = np.sqrt(
            (thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2
        )
        return distance < PINCH_THRESHOLD

    def process_frame(self, frame):
        """处理帧，返回手势信息"""
        frame_h, frame_w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gesture_info = {
            "hand_detected": False,
            "gesture": "none",
            "finger_pos": None,
        }

        mp_image = MpImage(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.timestamp += 1

        detection_result = self.landmarker.detect_for_video(mp_image, self.timestamp)

        if not detection_result.hand_landmarks:
            # 手离开画面，释放拖动，重置相对移动状态
            if self.is_dragging:
                self.is_dragging = False
                pyautogui.mouseUp()
                print("释放拖动（手离开画面）")
            self.prev_finger_pos = None
            self.smooth_dx = 0.0
            self.smooth_dy = 0.0
            self.gesture_history.clear()
            return frame, gesture_info

        gesture_info["hand_detected"] = True
        hand_landmarks = detection_result.hand_landmarks[0]

        # 绘制手部关键点
        self._draw_hand(frame, hand_landmarks, frame_w, frame_h)

        # 获取手指状态
        fingers = self.get_finger_state(hand_landmarks)
        is_pinch = self.is_pinch(hand_landmarks)

        # 获取食指位置
        index_tip = hand_landmarks[8]
        index_x = int(index_tip.x * frame_w)
        index_y = int(index_tip.y * frame_h)
        gesture_info["finger_pos"] = (index_x, index_y)

        # 冷却计数器
        if self.pinch_cooldown > 0:
            self.pinch_cooldown -= 1

        # 计算相对位移（用于移动和拖动）
        cur_pos = (index_x, index_y)
        if self.prev_finger_pos is not None:
            raw_dx = (cur_pos[0] - self.prev_finger_pos[0]) * MOUSE_SPEED * self.PIXEL_SCALE
            raw_dy = (cur_pos[1] - self.prev_finger_pos[1]) * MOUSE_SPEED * self.PIXEL_SCALE
        else:
            raw_dx, raw_dy = 0.0, 0.0

        # ---- 第1步：检测本帧原始手势 ----
        if self.is_fist(fingers):
            raw_gesture = "fist"
        elif is_pinch and self.pinch_cooldown == 0:
            raw_gesture = "pinch"
        elif self.is_index_only(fingers):
            raw_gesture = "index"
        else:
            raw_gesture = "idle"

        # ---- 第2步：手势稳定判定（连续 N 帧同一手势才生效）----
        self.gesture_history.append(raw_gesture)
        if len(self.gesture_history) > GESTURE_HOLD_FRAMES:
            self.gesture_history.pop(0)

        if len(self.gesture_history) >= GESTURE_HOLD_FRAMES and len(set(self.gesture_history)) == 1:
            gesture = self.gesture_history[-1]  # 稳定手势
        else:
            gesture = "idle"  # 手势不稳定，视为无操作

        # ---- 第3步：根据稳定手势执行操作 ----
        if gesture == "fist":
            # 握拳 = 拖动（相对移动）
            if not self.is_dragging:
                self.is_dragging = True
                self.prev_finger_pos = None
                self.smooth_dx = 0.0
                self.smooth_dy = 0.0
                pyautogui.mouseDown()
                print("开始拖动")

            if self.prev_finger_pos is not None:
                self.smooth_dx = self.SMOOTH_ALPHA * raw_dx + (1 - self.SMOOTH_ALPHA) * self.smooth_dx
                self.smooth_dy = self.SMOOTH_ALPHA * raw_dy + (1 - self.SMOOTH_ALPHA) * self.smooth_dy
                pyautogui.move(int(self.smooth_dx), int(self.smooth_dy))
            self.prev_finger_pos = cur_pos
            gesture_info["gesture"] = "dragging"

            cv2.circle(frame, (index_x, index_y), 15, (0, 0, 255), -1)
            cv2.putText(frame, "DRAGGING", (index_x + 20, index_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        elif gesture == "pinch":
            # 捏合 = 单击
            if self.is_dragging:
                self.is_dragging = False
                pyautogui.mouseUp()

            pyautogui.click()
            self.pinch_cooldown = 15
            self.prev_finger_pos = None
            self.gesture_history.clear()  # 清空历史，防止连续触发
            gesture_info["gesture"] = "click"

            thumb_tip = hand_landmarks[4]
            tx, ty = int(thumb_tip.x * frame_w), int(thumb_tip.y * frame_h)
            cv2.line(frame, (index_x, index_y), (tx, ty), (0, 255, 255), 3)
            cv2.circle(frame, ((index_x + tx) // 2, (index_y + ty) // 2), 10, (0, 255, 255), -1)
            cv2.putText(frame, "CLICK", (index_x + 20, index_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        elif gesture == "index":
            # 数字"1"手势 = 移动鼠标（相对移动）
            if self.is_dragging:
                self.is_dragging = False
                pyautogui.mouseUp()

            if self.prev_finger_pos is not None:
                self.smooth_dx = self.SMOOTH_ALPHA * raw_dx + (1 - self.SMOOTH_ALPHA) * self.smooth_dx
                self.smooth_dy = self.SMOOTH_ALPHA * raw_dy + (1 - self.SMOOTH_ALPHA) * self.smooth_dy
                pyautogui.move(int(self.smooth_dx), int(self.smooth_dy))
            self.prev_finger_pos = cur_pos
            gesture_info["gesture"] = "moving"

            cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)
            cv2.putText(frame, "MOVING", (index_x + 20, index_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        else:
            # 无操作
            if self.is_dragging:
                self.is_dragging = False
                pyautogui.mouseUp()

            self.prev_finger_pos = None
            self.smooth_dx = 0.0
            self.smooth_dy = 0.0
            gesture_info["gesture"] = "idle"
            cv2.putText(frame, "IDLE", (index_x + 20, index_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)

        # 绘制手指状态
        self._draw_finger_status(frame, fingers, gesture_info["gesture"])

        return frame, gesture_info

    def _draw_hand(self, frame, landmarks, frame_w, frame_h):
        """绘制手部关键点和连接线"""
        for landmark in landmarks:
            x, y = int(landmark.x * frame_w), int(landmark.y * frame_h)
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for s, e in connections:
            x1, y1 = int(landmarks[s].x * frame_w), int(landmarks[s].y * frame_h)
            x2, y2 = int(landmarks[e].x * frame_w), int(landmarks[e].y * frame_h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def _draw_finger_status(self, frame, fingers, gesture):
        """绘制手指状态"""
        y = 150
        for name in ["thumb", "index", "middle", "ring", "pinky"]:
            state = fingers[name]
            color = (0, 255, 0) if state else (0, 0, 255)
            text = f"{name}: {'Open' if state else 'Closed'}"
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y += 25

        # 手势状态
        gesture_colors = {
            "moving": (0, 255, 0),
            "dragging": (0, 0, 255),
            "click": (0, 255, 255),
            "idle": (128, 128, 128),
            "none": (128, 128, 128),
        }
        color = gesture_colors.get(gesture, (128, 128, 128))
        cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def load_model(model_name: str = "yolov8n.pt") -> YOLO:
    print(f"正在加载模型: {model_name}")
    model = YOLO(model_name)
    print("模型加载完成")
    return model


def draw_detection(frame, box, confidence: float):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    label = f"Person {confidence:.2%}"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (255, 0, 0), -1)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def detect_persons(model: YOLO, frame):
    results = model(frame, verbose=False)[0]
    person_count = 0
    for box in results.boxes:
        if int(box.cls[0]) == PERSON_CLASS_ID and float(box.conf[0]) >= CONFIDENCE_THRESHOLD:
            person_count += 1
            draw_detection(frame, box.xyxy[0], float(box.conf[0]))
    return frame, person_count


def draw_ui(frame, person_count: int, gesture_info: dict):
    cv2.putText(frame, f"Persons: {person_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if GESTURE_ENABLED:
        if gesture_info["hand_detected"]:
            gesture = gesture_info["gesture"]
            colors = {"moving": (0, 255, 0), "dragging": (0, 0, 255), "click": (0, 255, 255)}
            color = colors.get(gesture, (128, 128, 128))
            cv2.putText(frame, f"Hand: {gesture.upper()}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            cv2.putText(frame, "Hand: Not Detected", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)

    cv2.putText(frame, "Press 'q' to quit", (frame.shape[1] - 200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    gesture_controller = None
    if GESTURE_ENABLED:
        print("正在初始化手势控制器...")
        gesture_controller = HandGestureController()
        print("手势控制器就绪")

    model = load_model("yolov8n.pt")

    print("正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误: 无法打开摄像头!")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("=" * 50)
    print("程序已启动")
    print("=" * 50)
    print("手势说明：")
    print("  - 数字'1'手势（食指伸直，其他弯曲）：移动鼠标")
    print("  - 握拳：拖动")
    print("  - 食指+拇指捏合：单击")
    print("  - 张开手掌：无操作")
    print("  - 按 'q' 退出")
    print("=" * 50)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame, person_count = detect_persons(model, frame)

            gesture_info = {"hand_detected": False, "gesture": "none", "finger_pos": None}
            if GESTURE_ENABLED and gesture_controller:
                frame, gesture_info = gesture_controller.process_frame(frame)

            draw_ui(frame, person_count, gesture_info)
            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n用户请求退出")
                break

    except KeyboardInterrupt:
        print("\n程序被中断")
    finally:
        if gesture_controller and gesture_controller.is_dragging:
            pyautogui.mouseUp()
        cap.release()
        cv2.destroyAllWindows()
        print("程序已退出")


if __name__ == "__main__":
    main()
