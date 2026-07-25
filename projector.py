import cv2
import json
import os
import numpy as np
from screeninfo import get_monitors
import config


class Projector:

    def __init__(self):

        monitors = get_monitors()
        if len(monitors) < 2:
            raise Exception("No projector detected.")

        self.projector = monitors[1]

        self.base_img = cv2.imread(config.IMAGE_PATH)
        if self.base_img is None:
            raise Exception("Image load failed.")

        self.base_img = cv2.resize(
            self.base_img,
            (self.projector.width,
             self.projector.height)
        )

        self.proj_points = [
            [0, 0],
            [self.projector.width, 0],
            [self.projector.width, self.projector.height],
            [0, self.projector.height]
        ]

        self.load_calibration()
        self.setup_window()

    def load_calibration(self):
        if os.path.exists(config.PROJECTOR_CALIB_FILE):
            with open(config.PROJECTOR_CALIB_FILE, "r") as f:
                data = json.load(f)
                if data.get("resolution") == [
                        self.projector.width,
                        self.projector.height]:
                    self.proj_points = data["points"]

    def save_calibration(self):
        with open(config.PROJECTOR_CALIB_FILE, "w") as f:
            json.dump({
                "resolution": [
                    self.projector.width,
                    self.projector.height
                ],
                "points": self.proj_points
            }, f, indent=4)

    def setup_window(self):
        cv2.namedWindow("Projection", cv2.WINDOW_NORMAL)
        cv2.moveWindow("Projection",
                       self.projector.x,
                       self.projector.y)
        cv2.setWindowProperty("Projection",
                              cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN)

    def warp(self):

        pts_src = np.array([
            [0, 0],
            [self.projector.width, 0],
            [self.projector.width, self.projector.height],
            [0, self.projector.height]
        ], dtype=np.float32)

        pts_dst = np.array(self.proj_points, dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)

        warped = cv2.warpPerspective(
            self.base_img,
            matrix,
            (self.projector.width,
             self.projector.height)
        )

        return warped