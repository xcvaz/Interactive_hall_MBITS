import cv2
import mediapipe as mp
import json
import os
import sys
import time
import numpy as np
from screeninfo import get_monitors

# ===============================
# SETTINGS
# ===============================

IMAGE_PATH = "mbits.jpeg"
PROJECTOR_CALIB_FILE = "calibration.json"
ITEMS_FILE = "items_camera_space.json"

ENABLE_PROJECTOR_CALIBRATION = True
ENABLE_ITEM_CALIBRATION = False

SAMPLES_FOR_AVERAGE = 20

LEFT_CAM_INDEX = 2
RIGHT_CAM_INDEX = 0

CAM_WIDTH = 640
CAM_HEIGHT = 480

# ===============================
# PROJECTOR SETUP
# ===============================

monitors = get_monitors()
if len(monitors) < 2:
    print("No projector detected.")
    sys.exit()

projector = monitors[1]
print("Projector resolution:", projector.width, projector.height)

img = cv2.imread(IMAGE_PATH)
if img is None:
    print("Image load failed.")
    sys.exit()

base_img = cv2.resize(img, (projector.width, projector.height))

# ===============================
# LOAD PROJECTOR CALIBRATION
# ===============================

proj_points = [
    [0, 0],
    [projector.width, 0],
    [projector.width, projector.height],
    [0, projector.height]
]

if os.path.exists(PROJECTOR_CALIB_FILE):
    with open(PROJECTOR_CALIB_FILE, "r") as f:
        data = json.load(f)
        if data.get("resolution") == [projector.width, projector.height]:
            proj_points = data["points"]
            print("Loaded projector calibration.")

selected_corner = -1
dragging = False

def mouse_callback(event, x, y, flags, param):
    global selected_corner, dragging, proj_points

    if not ENABLE_PROJECTOR_CALIBRATION:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        for i, p in enumerate(proj_points):
            if abs(x - p[0]) < 20 and abs(y - p[1]) < 20:
                selected_corner = i
                dragging = True
                break

    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        proj_points[selected_corner] = [x, y]

    elif event == cv2.EVENT_LBUTTONUP:
        dragging = False
        selected_corner = -1

cv2.namedWindow("Projection", cv2.WINDOW_NORMAL)
cv2.moveWindow("Projection", projector.x, projector.y)
cv2.setWindowProperty("Projection",
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)
cv2.setMouseCallback("Projection", mouse_callback)

# ===============================
# LOAD ITEMS
# ===============================

item_positions = {
    "left_camera": {},
    "right_camera": {}
}

if os.path.exists(ITEMS_FILE):
    with open(ITEMS_FILE, "r") as f:
        item_positions = json.load(f)

# ===============================
# MEDIAPIPE INIT
# ===============================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands_left = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.8
)

hands_right = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.8
)

# ===============================
# CAMERA INIT
# ===============================

cap_left = cv2.VideoCapture(LEFT_CAM_INDEX)
cap_right = cv2.VideoCapture(RIGHT_CAM_INDEX)

cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

# ===============================
# SMOOTHING BUFFERS
# ===============================

left_buffer = {"x": [], "y": [], "z": []}
right_buffer = {"x": [], "y": [], "z": []}

# ===============================
# MAIN LOOP
# ===============================

while True:

    # ----- Projector Warp -----
    pts_src = np.array([
        [0, 0],
        [projector.width, 0],
        [projector.width, projector.height],
        [0, projector.height]
    ], dtype=np.float32)

    pts_dst = np.array(proj_points, dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)

    warped = cv2.warpPerspective(base_img, matrix,
                                 (projector.width, projector.height))

    if ENABLE_PROJECTOR_CALIBRATION:
        for p in proj_points:
            cv2.circle(warped, tuple(p), 15, (0, 0, 255), -1)

    # ================= LEFT CAMERA =================

    ret_l, frame_l = cap_left.read()
    left_x = left_y = left_z = None

    if ret_l:
        frame_l = cv2.flip(frame_l, 1)
        frame_l = cv2.resize(frame_l, (CAM_WIDTH, CAM_HEIGHT))
        rgb_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2RGB)

        result_l = hands_left.process(rgb_l)

        if result_l.multi_hand_landmarks:
            for hand_landmarks in result_l.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame_l,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                index_tip = hand_landmarks.landmark[8]

                left_buffer["x"].append(index_tip.x)
                left_buffer["y"].append(index_tip.y)
                left_buffer["z"].append(index_tip.z)

                if len(left_buffer["x"]) > SAMPLES_FOR_AVERAGE:
                    left_buffer["x"].pop(0)
                    left_buffer["y"].pop(0)
                    left_buffer["z"].pop(0)

                left_x = float(np.mean(left_buffer["x"]))
                left_y = float(np.mean(left_buffer["y"]))
                left_z = float(np.mean(left_buffer["z"]))

                cv2.putText(frame_l,
                            f"X:{left_x:.3f} Y:{left_y:.3f} Z:{left_z:.3f}",
                            (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

        cv2.imshow("Left Camera", frame_l)

    # ================= RIGHT CAMERA =================

    ret_r, frame_r = cap_right.read()
    right_x = right_y = right_z = None

    if ret_r:
        frame_r = cv2.flip(frame_r, 1)
        frame_r = cv2.resize(frame_r, (CAM_WIDTH, CAM_HEIGHT))
        rgb_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2RGB)

        result_r = hands_right.process(rgb_r)

        if result_r.multi_hand_landmarks:
            for hand_landmarks in result_r.multi_hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame_r,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                index_tip = hand_landmarks.landmark[8]

                right_buffer["x"].append(index_tip.x)
                right_buffer["y"].append(index_tip.y)
                right_buffer["z"].append(index_tip.z)

                if len(right_buffer["x"]) > SAMPLES_FOR_AVERAGE:
                    right_buffer["x"].pop(0)
                    right_buffer["y"].pop(0)
                    right_buffer["z"].pop(0)

                right_x = float(np.mean(right_buffer["x"]))
                right_y = float(np.mean(right_buffer["y"]))
                right_z = float(np.mean(right_buffer["z"]))

                cv2.putText(frame_r,
                            f"X:{right_x:.3f} Y:{right_y:.3f} Z:{right_z:.3f}",
                            (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

        cv2.imshow("Right Camera", frame_r)

    key = cv2.waitKey(1)

    # ===== Save projector calibration =====
    if ENABLE_PROJECTOR_CALIBRATION and key == ord('s'):
        with open(PROJECTOR_CALIB_FILE, "w") as f:
            json.dump({
                "resolution": [projector.width, projector.height],
                "points": proj_points
            }, f, indent=4)
        print("Projector calibration saved.")

    # ===== Save LEFT item =====
    if key == ord('l') and left_x is not None:
        name = input("Item name (LEFT): ")
        item_positions["left_camera"][name] = {
            "x": left_x,
            "y": left_y,
            "z": left_z,
            "radius_xy": 0.05,
            "radius_z": 0.08
        }
        with open(ITEMS_FILE, "w") as f:
            json.dump(item_positions, f, indent=4)
        print("Saved LEFT:", name)

    # ===== Save RIGHT item =====
    if key == ord('r') and right_x is not None:
        name = input("Item name (RIGHT): ")
        item_positions["right_camera"][name] = {
            "x": right_x,
            "y": right_y,
            "z": right_z,
            "radius_xy": 0.05,
            "radius_z": 0.08
        }
        with open(ITEMS_FILE, "w") as f:
            json.dump(item_positions, f, indent=4)
        print("Saved RIGHT:", name)

    # ===== Detection =====
    if left_x is not None:
        for name, data in item_positions["left_camera"].items():
            if ((left_x - data["x"])**2 + (left_y - data["y"])**2)**0.5 < data["radius_xy"] \
               and abs(left_z - data["z"]) < data["radius_z"]:
                cv2.putText(warped, f"{name} (LEFT)",
                            (100,100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2, (0,255,0), 4)

    if right_x is not None:
        for name, data in item_positions["right_camera"].items():
            if ((right_x - data["x"])**2 + (right_y - data["y"])**2)**0.5 < data["radius_xy"] \
               and abs(right_z - data["z"]) < data["radius_z"]:
                cv2.putText(warped, f"{name} (RIGHT)",
                            (100,100),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2, (255,0,0), 4)

    cv2.imshow("Projection", warped)

    if key == 27:
        break

    time.sleep(0.01)

cap_left.release()
cap_right.release()
cv2.destroyAllWindows()