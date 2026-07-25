import cv2
import time
import config
from projector import Projector
from cameras import DualCamera
from detection import ItemDetection
from video_overlay import VideoOverlay


projector = Projector()
camera = DualCamera()
detector = ItemDetection()
video = VideoOverlay()

while True:

    warped = projector.warp()

    # -----------------------------------------
    # VIDEO CALIBRATION MODE
    # -----------------------------------------
    if config.ENABLE_VIDEO_CALIBRATION:

        warped = video.overlay(warped)
        cv2.imshow("Projection", warped)

        key = cv2.waitKey(1)
        video.handle_key(key)

        if key == ord('v'):
            video.save_calibration()

        if key == 27:
            break

        time.sleep(0.01)
        continue


    # -----------------------------------------
    # CAMERA UPDATE (for both other modes)
    # -----------------------------------------
    frame_l, frame_r, lx, ly, lz, rx, ry, rz = camera.update()

    # -----------------------------------------
    # ITEM CALIBRATION MODE
    # -----------------------------------------
    if config.ENABLE_ITEM_CALIBRATION:

        if frame_l is not None:
            cv2.imshow("Left Camera", frame_l)

        if frame_r is not None:
            cv2.imshow("Right Camera", frame_r)

        cv2.imshow("Projection", warped)

        key = cv2.waitKey(1)

        # Save LEFT item
        if key == ord('l') and lx is not None:
            name = input("Item name (LEFT): ")

            detector.items["left_camera"][name] = {
                "x": lx,
                "y": ly,
                "z": lz,
                "radius_xy": 0.05,
                "radius_z": 0.08
            }

            detector.save()
            print("Saved LEFT:", name)

        # Save RIGHT item
        if key == ord('r') and rx is not None:
            name = input("Item name (RIGHT): ")

            detector.items["right_camera"][name] = {
                "x": rx,
                "y": ry,
                "z": rz,
                "radius_xy": 0.05,
                "radius_z": 0.08
            }

            detector.save()
            print("Saved RIGHT:", name)

        if key == 27:
            break

        time.sleep(0.01)
        continue


    # -----------------------------------------
    # NORMAL OPERATION MODE
    # -----------------------------------------

    left_hit = detector.detect(lx, ly, lz, "left_camera")
    right_hit = detector.detect(rx, ry, rz, "right_camera")

    if left_hit:
        video.play(left_hit)

    if right_hit:
        video.play(right_hit)

    warped = video.overlay(warped)

    if frame_l is not None:
        cv2.imshow("Left Camera", frame_l)

    if frame_r is not None:
        cv2.imshow("Right Camera", frame_r)

    cv2.imshow("Projection", warped)

    key = cv2.waitKey(1)

    if key == 27:
        break

    time.sleep(0.01)

cv2.destroyAllWindows()