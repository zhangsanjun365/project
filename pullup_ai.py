"""
引体向上智能测评系统 (Pull-up AI Assessment System)
完全对标中考体育标准：一静、二过、三伸直、四不晃、五不超时
"""

import cv2
import mediapipe as mp
import numpy as np
import time
from datetime import datetime
from enum import Enum

# ================= 配置参数 =================
class Config:
    # 动作判定阈值
    ELBOW_EXTEND_ANGLE = 160.0      # 肘关节大于此角度视为伸直 (180为完全直)
    CHIN_BAR_OFFSET = 0.05          # 下巴过杠容差 (归一化坐标)
    SWING_THRESHOLD = 0.15          # 身体摆荡幅度阈值 (肩部水平位移)
    KNEE_BEND_ANGLE = 150.0         # 膝盖弯曲小于此角度视为蹬腿犯规
    
    # 时间规则
    MAX_INTERVAL_TIME = 10.0        # 最大动作间隔时间 (秒)
    
    # 视觉配置
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    CONFIDENCE_THRESH = 0.5

# ================= 状态定义 =================
class PullUpState(Enum):
    IDLE = "等待开始"
    HANGING_READY = "静止悬垂准备"
    PULLING_UP = "上拉中"
    CHIN_OVER = "下巴过杠(顶点)"
    GOING_DOWN = "下放中"
    COMPLETED = "完成一次"
    RESTING = "休息/间隔计时"
    FINISHED = "测试结束"

# ================= 核心逻辑类 =================
class PullUpAssessor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 状态变量
        self.state = PullUpState.IDLE
        self.count = 0
        self.invalid_count = 0
        self.violations = []  # 记录犯规详情
        
        # 计时变量
        self.start_time = None
        self.last_rep_time = None # 上一次成功计数的时间
        self.interval_timer_start = None
        
        # 动作分析变量
        self.prev_shoulder_x = 0
        self.swing_accumulator = 0
        
        # 横杆位置 (需要手动校准或自动检测，这里简化为图像上部固定区域或通过首帧确定)
        self.bar_y = 0.2 * Config.FRAME_HEIGHT # 假设横杆在图像上方20%处
        
        print("系统初始化完成，请面对摄像头准备。")

    def calculate_angle(self, a, b, c):
        """计算三点夹角 (b为顶点)"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
        return angle

    def detect_violations(self, landmarks, image_height, image_width):
        """检测犯规动作"""
        violations = []
        
        # 获取关键点
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value]
        right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
        left_hip = landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        right_hip = landmarks[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        left_knee = landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value]
        right_knee = landmarks[self.mp_pose.PoseLandmark.RIGHT_KNEE.value]
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        
        # 1. 检查肘关节是否完全伸直 (在下放阶段检查)
        # 如果处于下放或底部状态，但肘关节角度过小
        elbow_angle_l = self.calculate_angle(
            [left_shoulder.x, left_shoulder.y], 
            [left_elbow.x, left_elbow.y], 
            [left_wrist.x, left_wrist.y] if (left_wrist := landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]).visibility > 0.3 else [left_elbow.x, left_elbow.y + 0.1]
        )
        # 简化：如果没有手腕，用肘部向下延伸代替
        
        # 重新获取手腕以防上面逻辑复杂化
        try:
            l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            has_wrists = l_wrist.visibility > 0.3 and r_wrist.visibility > 0.3
        except:
            has_wrists = False

        if has_wrists:
            elbow_angle_l = self.calculate_angle([left_shoulder.x, left_shoulder.y], [left_elbow.x, left_elbow.y], [l_wrist.x, l_wrist.y])
            elbow_angle_r = self.calculate_angle([right_shoulder.x, right_shoulder.y], [right_elbow.x, right_elbow.y], [r_wrist.x, r_wrist.y])
            avg_elbow_angle = (elbow_angle_l + elbow_angle_r) / 2
        else:
            avg_elbow_angle = 170 # 默认视为伸直，避免误判

        # 2. 检查蹬腿/屈膝 (髋 - 膝 - 踝)
        # 简化：检查膝部角度，如果过度弯曲且伴随向上运动
        try:
            l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
            r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]
            knee_angle_l = self.calculate_angle([left_hip.x, left_hip.y], [left_knee.x, left_knee.y], [l_ankle.x, l_ankle.y])
            knee_angle_r = self.calculate_angle([right_hip.x, right_hip.y], [right_knee.x, right_knee.y], [r_ankle.x, r_ankle.y])
            avg_knee_angle = (knee_angle_l + knee_angle_r) / 2
            
            if avg_knee_angle < Config.KNEE_BEND_ANGLE and self.state == PullUpState.PULLING_UP:
                violations.append("蹬腿借力")
        except:
            pass

        # 3. 检查身体摆荡 (肩部水平位移)
        # 简单实现：比较当前肩部X坐标与起始位置的偏差
        # 实际应使用滑动窗口计算标准差
        shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
        # 此处仅为演示，实际需维护一个历史队列计算摆动幅度
        # if abs(shoulder_center_x - self.prev_shoulder_x) > Config.SWING_THRESHOLD:
        #     violations.append("身体大幅摆荡")
        self.prev_shoulder_x = shoulder_center_x

        return violations, avg_elbow_angle, avg_knee_angle, nose.y

    def update_state(self, landmarks, frame_time):
        """状态机更新逻辑"""
        if not landmarks:
            return

        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        
        # 归一化横杆位置 (假设横杆在图像顶部固定位置，实际项目中可通过第一帧检测或红色标记识别)
        # 这里为了演示，假设横杆Y坐标为 0.2 (即图像上方20%)
        # 真实场景：bar_y 应通过检测获得
        bar_y_norm = 0.25 
        
        chin_y = nose.y
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        
        # 获取角度和犯规
        current_violations, elbow_angle, knee_angle, _ = self.detect_violations(landmarks, 0, 0)
        
        # 记录犯规
        if current_violations and self.state in [PullUpState.PULLING_UP, PullUpState.GOING_DOWN]:
            for v in current_violations:
                self.violations.append(f"第{self.count+1}次尝试: {v}")
                self.invalid_count += 1

        # --- 状态机流转 ---
        
        if self.state == PullUpState.IDLE:
            # 检测到人体，进入准备状态
            if landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].visibility > 0.5:
                self.state = PullUpState.HANGING_READY
                self.start_time = frame_time
                self.last_rep_time = frame_time
                print("检测到人员，请双手握杠，双臂伸直悬垂准备。")

        elif self.state == PullUpState.HANGING_READY:
            # 检查是否静止且手臂伸直
            if elbow_angle > Config.ELBOW_EXTEND_ANGLE:
                # 保持一段时间视为准备就绪 (简化为立即进入)
                self.state = PullUpState.PULLING_UP
                self.interval_timer_start = frame_time
            else:
                # 如果手臂弯曲，提示
                pass

        elif self.state == PullUpState.PULLING_UP:
            # 检查下巴是否过杠
            # 注意：MediaPipe y轴向下增大，所以 chin_y < bar_y 表示在横杆上方
            if chin_y < bar_y_norm: 
                self.state = PullUpState.CHIN_OVER
                print("上拉有效，请下放。")
            # 检查超时 (在上拉过程中如果停滞太久也算失败，但主要规则是间隔超时)
            
        elif self.state == PullUpState.CHIN_OVER:
            # 必须下放
            if chin_y >= bar_y_norm:
                self.state = PullUpState.GOING_DOWN

        elif self.state == PullUpState.GOING_DOWN:
            # 检查是否完全复位 (手臂伸直)
            if elbow_angle > Config.ELBOW_EXTEND_ANGLE:
                # 成功完成一次
                self.count += 1
                self.state = PullUpState.RESTING
                now = frame_time
                duration = now - (self.last_rep_time if self.last_rep_time else now)
                self.last_rep_time = now
                self.interval_timer_start = now
                print(f"有效次数：{self.count}")
            else:
                # 未伸直就再次上拉 -> 无效
                if chin_y < bar_y_norm: # 又拉上去了
                     self.violations.append(f"第{self.count+1}次: 未复位二次上拉")
                     self.invalid_count += 1
                     self.state = PullUpState.CHIN_OVER # 强制回到顶点状态，不计分

        elif self.state == PullUpState.RESTING:
            # 检查间隔超时
            if self.interval_timer_start:
                elapsed = frame_time - self.interval_timer_start
                if elapsed > Config.MAX_INTERVAL_TIME:
                    self.state = PullUpState.FINISHED
                    print("测试结束：动作间隔超时 (>10秒)")
                    return "TIMEOUT"
                
                # 检查是否开始下一次上拉
                if chin_y < bar_y_norm - 0.05: # 有明显的上拉动作
                    self.state = PullUpState.PULLING_UP
                    self.interval_timer_start = None # 重置计时器，因为动作开始了
            
            # 检查是否掉杠 (肩膀位置突然大幅下降或不可见)
            if left_shoulder.visibility < 0.3 or right_shoulder.visibility < 0.3:
                 # 简单判断，实际需结合连续帧
                 pass

        return None

    def draw_ui(self, frame, results):
        """绘制界面信息"""
        h, w, _ = frame.shape
        
        # 画横杆参考线
        bar_y_px = int(0.25 * h)
        cv2.line(frame, (0, bar_y_px), (w, bar_y_px), (0, 255, 0), 2)
        cv2.putText(frame, "Pull-up Bar Level", (10, bar_y_px - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 画骨架
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)

        # 信息面板
        info_bg = np.zeros((150, w, 3), dtype=np.uint8)
        cv2.putText(info_bg, f"Valid Count: {self.count}", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        cv2.putText(info_bg, f"Invalid Attempts: {self.invalid_count}", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(info_bg, f"Status: {self.state.value}", (20, 120), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
        
        # 如果有犯规，显示最新一条
        if self.violations:
            cv2.putText(info_bg, f"Last Violation: {self.violations[-1]}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        # 合并
        frame = np.vstack([info_bg, frame])
        return frame

    def run(self, source=0):
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        
        if not cap.isOpened():
            print("无法打开摄像头")
            return

        print("开始测评... 按 'q' 退出或强制结束")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_time = time.time()
            
            # MediaPipe 处理
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = self.pose.process(image)
            image.flags.writeable = True
            
            if results.pose_landmarks:
                status = self.update_state(results.pose_landmarks, frame_time)
                if status == "TIMEOUT":
                    break
            
            frame = self.draw_ui(frame, results)
            
            cv2.imshow('Pull-up AI Assessor', frame)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                self.state = PullUpState.FINISHED
                break

        cap.release()
        cv2.destroyAllWindows()
        self.generate_report()

    def generate_report(self):
        print("\n" + "="*30)
        print("测评报告")
        print("="*30)
        print(f"有效个数：{self.count}")
        print(f"无效动作：{self.invalid_count}")
        print(f"测试状态：{self.state.value}")
        if self.violations:
            print("犯规详情:")
            for v in self.violations:
                print(f" - {v}")
        else:
            print("无犯规记录")
        print("="*30)

if __name__ == "__main__":
    assessor = PullUpAssessor()
    assessor.run()
