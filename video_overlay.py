import cv2
import json
import os
import config
import pygame


class VideoOverlay:

    def __init__(self):
        
        pygame.mixer.init()
        self.current_sound = None

        self.players = {}
        self.positions = {}
        self.active = None

        self.selected = None
        self.dragging = False
        self.resizing = False
        self.resize_corner = None

        self.offset_x = 0
        self.offset_y = 0

        if os.path.exists(config.VIDEO_CALIB_FILE):
            with open(config.VIDEO_CALIB_FILE, "r") as f:
                self.positions = json.load(f)

        if config.ENABLE_VIDEO_CALIBRATION:
            self.load_all_videos()
            cv2.setMouseCallback("Projection",
                                 self.mouse_callback)

    # ------------------------------------------------

    def load_all_videos(self):

        for file in os.listdir(config.VIDEO_FOLDER):

            if file.endswith(".mp4"):

                name = file.replace(".mp4", "")
                path = os.path.join(config.VIDEO_FOLDER, file)

                self.players[name] = cv2.VideoCapture(path)

                if name not in self.positions:
                    self.positions[name] = {
                        "x": 100,
                        "y": 100,
                        "width": 400,
                        "height": 300,
                        "alpha": 1.0
                    }

        if self.players:
            self.selected = list(self.players.keys())[0]

    # ------------------------------------------------
    # KEYBOARD CONTROL
    # ------------------------------------------------

    def handle_key(self, key):

        if not config.ENABLE_VIDEO_CALIBRATION:
            return

        names = list(self.players.keys())

        if not names:
            return

        # TAB → cycle selection
        if key == 9:
            index = names.index(self.selected)
            index = (index + 1) % len(names)
            self.selected = names[index]

        if not self.selected:
            return

        pos = self.positions[self.selected]

        # Resize with + -
        if key == ord('+'):
            pos["width"] += 10
            pos["height"] += 10

        if key == ord('-'):
            pos["width"] -= 10
            pos["height"] -= 10

        # Alpha adjust
        if key == ord(']'):
            pos["alpha"] = min(1.0, pos["alpha"] + 0.05)

        if key == ord('['):
            pos["alpha"] = max(0.0, pos["alpha"] - 0.05)

    # ------------------------------------------------
    # MOUSE INTERACTION
    # ------------------------------------------------

    def mouse_callback(self, event, x, y, flags, param):

        if not config.ENABLE_VIDEO_CALIBRATION:
            return

        if not self.selected:
            return

        pos = self.positions[self.selected]
        px, py = pos["x"], pos["y"]
        pw, ph = pos["width"], pos["height"]

        corner_size = 15

        # Bottom-right resize handle
        in_corner = (
            px+pw-corner_size <= x <= px+pw and
            py+ph-corner_size <= y <= py+ph
        )

        if event == cv2.EVENT_LBUTTONDOWN:

            if in_corner:
                self.resizing = True
                self.resize_corner = "br"
            elif px <= x <= px+pw and py <= y <= py+ph:
                self.dragging = True
                self.offset_x = x - px
                self.offset_y = y - py

        elif event == cv2.EVENT_MOUSEMOVE:

            if self.dragging:
                pos["x"] = x - self.offset_x
                pos["y"] = y - self.offset_y

            if self.resizing:
                pos["width"] = max(50, x - px)
                pos["height"] = max(50, y - py)

        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
            self.resizing = False

    # ------------------------------------------------
    # SAVE
    # ------------------------------------------------

    def save_calibration(self):

        with open(config.VIDEO_CALIB_FILE, "w") as f:
            json.dump(self.positions, f, indent=4)

        print("Video calibration saved.")

    # ------------------------------------------------
    # NORMAL PLAY
    # ------------------------------------------------

    def play(self, name):

        if config.ENABLE_VIDEO_CALIBRATION:
            return

        # Load video if not loaded
        if name not in self.players:

            video_path = os.path.join(
                config.VIDEO_FOLDER,
                name + ".mp4"
            )

            if not os.path.exists(video_path):
                return

            self.players[name] = cv2.VideoCapture(video_path)

        self.active = name

        # ---- PLAY AUDIO ONCE ----
        sound_path = os.path.join(
            config.SOUND_FOLDER,
            name + ".mp3"
        )

        if os.path.exists(sound_path):

            try:
                pygame.mixer.stop()
                self.current_sound = pygame.mixer.Sound(sound_path)
                self.current_sound.play()
            except Exception as e:
                print("Audio error:", e)

    # ------------------------------------------------
    # OVERLAY
    # ------------------------------------------------

    def overlay(self, frame):

        # ---------------- CALIBRATION MODE ----------------
        if config.ENABLE_VIDEO_CALIBRATION:

            for name, cap in self.players.items():

                ret, video_frame = cap.read()

                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                pos = self.positions[name]
                #print("POSISTION OF CURRENT INSTRUMENT {name} ", pos)

                video_frame = cv2.resize(
                    video_frame,
                    (pos["width"], pos["height"])
                )

                x, y = pos["x"], pos["y"]
                h, w = video_frame.shape[:2]

                frame_h, frame_w = frame.shape[:2]

                # Calculate overflow
                overflow_left = max(0, -x)
                overflow_top = max(0, -y)
                overflow_right = max(0, (x + w) - frame_w)
                overflow_bottom = max(0, (y + h) - frame_h)

                # Calculate visible region inside frame
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(frame_w, x + w)
                y2 = min(frame_h, y + h)

                visible_w = x2 - x1
                visible_h = y2 - y1

                if visible_w <= 0 or visible_h <= 0:
                    continue

                # Crop correct portion of video
                video_crop = video_frame[
                    overflow_top : h - overflow_bottom,
                    overflow_left : w - overflow_right
                ]

                roi = frame[y1:y2, x1:x2]

                blended = cv2.addWeighted(
                    video_crop,
                    pos["alpha"],
                    roi,
                    1 - pos["alpha"],
                    0
                )

                frame[y1:y2, x1:x2] = blended

                # Border
                color = (255, 0, 0) if name == self.selected else (0, 255, 0)

                cv2.rectangle(frame,
                              (x, y),
                              (x+w, y+h),
                              color,
                              2)

                # Draw resize handle
                cv2.rectangle(frame,
                              (x+w-15, y+h-15),
                              (x+w, y+h),
                              color,
                              -1)

            return frame

        # ---------------- NORMAL MODE ----------------

        if not self.active:
            return frame

        cap = self.players.get(self.active)
        if cap is None:
            return frame

        ret, video_frame = cap.read()

        if not ret:
            cap.release()
            del self.players[self.active]
            self.active = None
            return frame

        pos = self.positions.get(
            self.active,
            {"x": 100,
             "y": 100,
             "width": 400,
             "height": 300,
             "alpha": 1.0}
        )
        #print("POSISTION OF CURRENT INSTRUMENT {name} ", pos)

        video_frame = cv2.resize(
            video_frame,
            (pos["width"], pos["height"])
        )

        x, y = pos["x"], pos["y"]
        h, w = video_frame.shape[:2]

        frame_h, frame_w = frame.shape[:2]

        # Calculate overflow
        overflow_left = max(0, -x)
        overflow_top = max(0, -y)
        overflow_right = max(0, (x + w) - frame_w)
        overflow_bottom = max(0, (y + h) - frame_h)

        # Calculate visible region inside frame
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + w)
        y2 = min(frame_h, y + h)

        visible_w = x2 - x1
        visible_h = y2 - y1

        if visible_w <= 0 or visible_h <= 0:
            return frame

        # Crop correct portion of video
        video_crop = video_frame[
            overflow_top : h - overflow_bottom,
            overflow_left : w - overflow_right
        ]

        roi = frame[y1:y2, x1:x2]

        blended = cv2.addWeighted(
            video_crop,
            pos["alpha"],
            roi,
            1 - pos["alpha"],
            0
        )

        frame[y1:y2, x1:x2] = blended

        return frame