import cv2
import mediapipe as mp
import numpy as np
import config


class DualCamera:

    def __init__(self):

        self.cap_left = cv2.VideoCapture(config.LEFT_CAM_INDEX)
        self.cap_right = cv2.VideoCapture(config.RIGHT_CAM_INDEX)

        self.cap_left.set(cv2.CAP_PROP_FRAME_WIDTH,
                          config.CAM_WIDTH)
        self.cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT,
                          config.CAM_HEIGHT)

        self.cap_right.set(cv2.CAP_PROP_FRAME_WIDTH,
                           config.CAM_WIDTH)
        self.cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT,
                           config.CAM_HEIGHT)

        self.mp_hands = mp.solutions.hands

        self.hands_left = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.8
        )

        self.hands_right = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.8
        )

        self.left_buffer = {"x": [], "y": [], "z": []}
        self.right_buffer = {"x": [], "y": [], "z": []}

    def process_camera(self, cap, hands, buffer):

        ret, frame = cap.read()
        if not ret:
            return None, None, None, None

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame,
                           (config.CAM_WIDTH,
                            config.CAM_HEIGHT))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        x = y = z = None

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                index_tip = hand_landmarks.landmark[8]

                buffer["x"].append(index_tip.x)
                buffer["y"].append(index_tip.y)
                buffer["z"].append(index_tip.z)

                if len(buffer["x"]) > config.SAMPLES_FOR_AVERAGE:
                    buffer["x"].pop(0)
                    buffer["y"].pop(0)
                    buffer["z"].pop(0)

                x = float(np.mean(buffer["x"]))
                y = float(np.mean(buffer["y"]))
                z = float(np.mean(buffer["z"]))

        return frame, x, y, z

    def update(self):

        frame_l, lx, ly, lz = self.process_camera(
            self.cap_left,
            self.hands_left,
            self.left_buffer
        )

        frame_r, rx, ry, rz = self.process_camera(
            self.cap_right,
            self.hands_right,
            self.right_buffer
        )

        return frame_l, frame_r, lx, ly, lz, rx, ry, rz