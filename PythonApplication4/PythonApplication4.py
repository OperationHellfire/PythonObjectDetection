import argparse
import math
import sys

import cv2
import numpy as np

"""

1) Load the video file as a runtime parameter (--video)
2) Detect and track the red object, position computed using MOMENTS
3) Remove artifacts (noise, holes) using morphological OPEN and CLOSE
4) Two windows: original + processed/thresholded
5) On the original image: draw a circle around the object and show left/right deviation as bars
"""  


def build_red_mask(bgr: np.ndarray) -> np.ndarray:
    """Red color segmentation in HSV + mask cleaning (OPEN and CLOSE). Returns 0/255 mask."""

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)

    lower_red = np.array([0, 140, 120])
    upper_red = np.array([10, 255, 245])
    mask0 = cv2.inRange(hsv, lower_red, upper_red)

    lower_red = np.array([160, 140, 120])
    upper_red = np.array([179, 255, 245])
    mask1 = cv2.inRange(hsv, lower_red, upper_red)

    final_mask = cv2.bitwise_or(mask0, mask1)

    final_mask = cv2.erode(final_mask, kernel, iterations=3)
    final_mask = cv2.dilate(final_mask, kernel, iterations=3)
    final_mask = cv2.dilate(final_mask, kernel, iterations=3)
    final_mask = cv2.erode(final_mask, kernel, iterations=3)

    return final_mask


def object_from_moments(mask_0_255: np.ndarray, min_area: float = 300.0):
    ret,thresh = cv2.threshold(mask_0_255,127,255,cv2.THRESH_BINARY)
 
    M = cv2.moments(thresh)

    cx = int(M["m10"] / (M["m00"] if M["m00"] != 0 else 1)) 
    cy = int(M["m01"] /  (M["m00"] if M["m00"] != 0 else 1))

    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cnt = contours[0]
    area = cv2.contourArea(cnt)
    area = min_area if area < min_area else area
    radius = int(math.sqrt(area / math.pi))
    return (cx, cy), area, radius


def draw_deviation_bars(img: np.ndarray, cx: int, width: int, y: int = 90,
                        bar_height: int = 16, margin: int = 10):
    starting_point = (cx+margin, y)
    ending_point = (cx-margin, y + bar_height)
    color = (0, 255, 0)
    if margin < 0:
        color = (0, 0, 255)
    cv2.rectangle(img, starting_point, ending_point, color, -1)

    



def main() -> int:

    parser = argparse.ArgumentParser(
        description="LAB1: Red object detection (moments + bars)"
    )
    parser.add_argument("--video", required=True,
                        help="Path to video file, e.g. sample.mp4")
    parser.add_argument("--min-area", type=float, default=300.0,
                        help="Minimum object area [px^2]")

    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)

    if not cap.isOpened():
        print(f"ERROR: Cannot open video file: {args.video}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    delay_ms = int(1000 / fps) if fps and fps > 1e-3 else 20

    while True:

        ok, frame = cap.read()
        if not ok:
            break

        height, width = frame.shape[:2]
        center_x = width // 2

        mask = build_red_mask(frame)
        center, area, radius = object_from_moments(mask, min_area=args.min_area)

        # Window 2: processed and thresholded (mask)
        cv2.imshow("Processed image (HSV mask + morphology)", mask)

        # Window 1: original + annotations
        vis = frame.copy()

        # Center line (for reference)
        cv2.line(vis, (center_x, 0), (center_x, height), (255, 255, 255), 1)

        if center is not None:

            cx, cy = center
            deviation = cx - center_x

            # Circle enclosing the object (radius from area, assuming circle)
            cv2.circle(vis, (cx, cy), max(radius, 1), (0, 0, 255), 2)
            cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)

            # Deviation bars
            draw_deviation_bars(vis, cx=cx, width=width, y=40, bar_height=16,margin=deviation)

        cv2.imshow("Original image (tracking + deviation)", vis)

        key = cv2.waitKey(delay_ms) & 0xFF
        if key in (ord("q"), 27):  # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

 