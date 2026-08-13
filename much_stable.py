"""
Lane Detection + Vehicle (QR Cube) Counting
--------------------------------------------
Connects to a DroidCam stream, auto-detects the 2 white lane-divider lines
using Hough line detection, splits the frame into 3 lanes, detects QR-coded
"vehicles" using pyzbar, and prints/overlays a live per-lane count.

Usage:
    python3 lane_vehicle_counter.py

Requirements:
    pip install opencv-python pyzbar numpy
    (Linux) sudo apt-get install libzbar0
    (Mac)   brew install zbar
    (Windows) pyzbar ships its own zbar dlls, usually works out of the box
"""

import cv2
import numpy as np
from pyzbar import pyzbar
import time

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DROIDCAM_URL = "http://192.168.1.54:4747/video"

# --- Lane detection behavior ---
# Lanes are detected fresh every frame via color + contour analysis (not
# memorized/calibrated-once): threshold for white pixels, find the resulting
# white blobs, keep the ones that are tall+thin (real divider tape, not a
# stray cube edge), and keep the 2 tallest (real lines run the full length
# of the road; false positives from cube corners are short). A light
# exponential-moving-average smooths only pixel-level flicker between
# consecutive frames, not "remembered" state.
SMOOTHING_ALPHA = 0.35            # higher = more responsive, lower = steadier
MIN_CONTOUR_AREA = 400            # px^2, filters out small noise blobs
MIN_LINE_HEIGHT_FRAC = 0.30       # candidate must span at least this much of frame height
MIN_ASPECT_RATIO = 3.0            # height/width - real tape lines are tall & thin

# Hough / white-line detection tuning
WHITE_S_MAX = 80          # max saturation to be considered "white"
WHITE_V_MIN = 150         # min brightness to be considered "white"
WHITE_MASK_CLOSE_KERNEL = 15      # bridges dashed/occluded segments of the line
WHITE_MASK_CLOSE_ITERATIONS = 3
WHITE_MASK_OPEN_KERNEL = 5        # removes small speckle noise


# ---------------------------------------------------------------------------
# LANE DETECTION
# ---------------------------------------------------------------------------
def detect_white_lane_lines(frame):
    """
    Detect the 2 white lane-divider lines by color + shape, fresh every
    frame — no memorization, no calibration phase.

    Approach:
      1. Threshold HSV for "white" (low saturation, high brightness) to get
         a binary mask of white pixels.
      2. Morphologically close small gaps (tape gets broken up by cube
         shadows/edges crossing it) and open away speckle noise.
      3. Find external contours (connected white blobs) in the mask.
      4. Keep blobs that are tall & thin (aspect ratio) and span a large
         enough fraction of the frame height — this is what distinguishes
         real full-length divider tape from short white artifacts (cube
         corners, glare, etc).
      5. Fit a line x = m*y + b through each kept blob's pixels
         (cv2.fitLine), take the 2 tallest blobs as the 2 dividers.

    Returns (lines, mask) where lines is a sorted list of up to 2 (m, b)
    tuples (sorted left-to-right by x-position at mid-height), and mask is
    the binary white mask (useful for debugging/visualization).
    """
    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, WHITE_V_MIN])
    upper_white = np.array([180, WHITE_S_MAX, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)

    close_kernel = np.ones((WHITE_MASK_CLOSE_KERNEL, WHITE_MASK_CLOSE_KERNEL), np.uint8)
    mask_clean = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, close_kernel, iterations=WHITE_MASK_CLOSE_ITERATIONS
    )
    open_kernel = np.ones((WHITE_MASK_OPEN_KERNEL, WHITE_MASK_OPEN_KERNEL), np.uint8)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, open_kernel, iterations=1)

    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_height = h * MIN_LINE_HEIGHT_FRAC
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_CONTOUR_AREA:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if ch < min_height:
            continue
        aspect = ch / max(cw, 1)
        if aspect < MIN_ASPECT_RATIO:
            continue

        vx, vy, x0, y0 = cv2.fitLine(c, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        if abs(vy) < 1e-6:
            continue  # degenerate (near-horizontal) fit, skip
        m = float(vx / vy)     # x = m*y + b
        b = float(x0 - m * y0)
        candidates.append({"m": m, "b": b, "height": ch, "area": area})

    if not candidates:
        return [], mask_clean

    # Real divider lines run the full length of the road; keep the tallest
    # (most vertically extensive) blobs as the true lines.
    candidates.sort(key=lambda c: -c["height"])
    top2 = candidates[:2]

    frame_mid_y = h / 2.0
    top2.sort(key=lambda c: c["m"] * frame_mid_y + c["b"])
    return [(c["m"], c["b"]) for c in top2], mask_clean


class LaneTracker:
    """
    Tracks the 2 lane divider lines (as x = m*y + b), updated live every
    frame from fresh color/contour detection. A light exponential moving
    average smooths frame-to-frame pixel noise (a few pixels of flicker)
    without "freezing" the result — if the road or camera actually moves,
    the tracked lines will follow within a few frames.
    """

    def __init__(self, frame_width, frame_height):
        self.w = frame_width
        self.h = frame_height
        self.lines = None       # becomes [(m0,b0), (m1,b1)] once first seen
        self.frames_seen = 0

    def update(self, detected_lines):
        """Feed one frame's fresh detection result. Call every frame."""
        if len(detected_lines) != 2:
            return  # keep previous lines; a single noisy/empty frame shouldn't reset us

        if self.lines is None:
            self.lines = detected_lines
        else:
            new_lines = []
            for (m_new, b_new), (m_old, b_old) in zip(detected_lines, self.lines):
                m = SMOOTHING_ALPHA * m_new + (1 - SMOOTHING_ALPHA) * m_old
                b = SMOOTHING_ALPHA * b_new + (1 - SMOOTHING_ALPHA) * b_old
                new_lines.append((m, b))
            self.lines = new_lines
        self.frames_seen += 1

    @property
    def ready(self):
        return self.lines is not None

    def boundary_x_at_y(self, line_idx, y):
        if self.lines is None:
            # Fallback: even vertical thirds until first real detection lands
            fallback = [self.w / 3.0, self.w * 2.0 / 3.0]
            return fallback[line_idx]
        m, b = self.lines[line_idx]
        return m * y + b

    def get_lane_for_point(self, x, y):
        """Classify a point using each divider's actual x-position at this y,
        so the lane boundary follows the road's perspective/tilt."""
        x1 = self.boundary_x_at_y(0, y)
        x2 = self.boundary_x_at_y(1, y)
        if x < x1:
            return 0  # Lane 1 (left)
        elif x < x2:
            return 1  # Lane 2 (middle)
        else:
            return 2  # Lane 3 (right)


# ---------------------------------------------------------------------------
# VEHICLE (QR) DETECTION
# ---------------------------------------------------------------------------
def detect_qr_vehicles(frame):
    """
    Detect and decode QR codes in the frame.
    Returns a list of dicts: {data, center_x, center_y, rect, polygon}
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    decoded_objects = pyzbar.decode(gray)

    vehicles = []
    for obj in decoded_objects:
        x, y, w, h = obj.rect
        cx = x + w / 2.0
        cy = y + h / 2.0
        try:
            data = obj.data.decode("utf-8")
        except UnicodeDecodeError:
            data = str(obj.data)
        vehicles.append(
            {
                "data": data,
                "center_x": cx,
                "center_y": cy,
                "rect": (x, y, w, h),
                "polygon": obj.polygon,
            }
        )
    return vehicles


# ---------------------------------------------------------------------------
# DRAWING
# ---------------------------------------------------------------------------
def draw_overlay(frame, lane_tracker, vehicles, lane_counts, fps, white_mask=None, show_mask=False):
    h, w = frame.shape[:2]

    line_color = (0, 255, 255) if lane_tracker.ready else (0, 0, 255)  # yellow=live, red=searching

    # Draw lane boundary lines as their true (possibly tilted) shape,
    # by plotting the line's x-position at the top and bottom of the frame.
    for i in range(2):
        x_top = int(lane_tracker.boundary_x_at_y(i, 0))
        x_bottom = int(lane_tracker.boundary_x_at_y(i, h))
        cv2.line(frame, (x_top, 0), (x_bottom, h), line_color, 2)

    if not lane_tracker.ready:
        cv2.putText(
            frame, "Searching for white lane lines...", (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA
        )

    # Lane labels + counts at top, positioned using each boundary's x at y=40
    label_y = 40
    x1 = lane_tracker.boundary_x_at_y(0, label_y)
    x2 = lane_tracker.boundary_x_at_y(1, label_y)
    lane_x_centers = [x1 / 2.0, (x1 + x2) / 2.0, (x2 + w) / 2.0]
    for i, cx in enumerate(lane_x_centers):
        label = f"Lane {i+1}: {lane_counts[i]}"
        cv2.putText(
            frame, label, (int(cx) - 60, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA
        )

    # Draw detected vehicles
    for v in vehicles:
        x, y, vw, vh = v["rect"]
        lane_idx = lane_tracker.get_lane_for_point(v["center_x"], v["center_y"])
        color = (255, 0, 0)
        cv2.rectangle(frame, (x, y), (x + vw, y + vh), color, 2)
        cv2.putText(
            frame, f"L{lane_idx+1}:{v['data'][:10]}", (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )
        cv2.circle(frame, (int(v["center_x"]), int(v["center_y"])), 4, (0, 0, 255), -1)

    cv2.putText(
        frame, f"FPS: {fps:.1f}  (press 'm' to toggle white-mask view)", (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA
    )

    if show_mask and white_mask is not None:
        # Picture-in-picture: show exactly what pixels are being classified
        # "white" and used for lane detection, so it's transparent what the
        # program is seeing (not a black box).
        mask_bgr = cv2.cvtColor(white_mask, cv2.COLOR_GRAY2BGR)
        pip_w = w // 3
        pip_h = int(pip_w * h / w)
        mask_small = cv2.resize(mask_bgr, (pip_w, pip_h))
        frame[10:10 + pip_h, w - pip_w - 10 : w - 10] = mask_small
        cv2.rectangle(
            frame, (w - pip_w - 10, 10), (w - 10, 10 + pip_h), (0, 255, 255), 2
        )
        cv2.putText(
            frame, "white mask", (w - pip_w - 5, 10 + pip_h + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

    return frame


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------
def main():
    print(f"Connecting to DroidCam stream: {DROIDCAM_URL}")
    cap = cv2.VideoCapture(DROIDCAM_URL)

    if not cap.isOpened():
        print("ERROR: Could not open video stream. Check the URL / phone connection.")
        return

    lane_tracker = None
    prev_time = time.time()
    fps = 0.0
    show_mask = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame, retrying...")
            time.sleep(0.5)
            continue

        h, w = frame.shape[:2]
        if lane_tracker is None:
            lane_tracker = LaneTracker(w, h)

        # --- Live lane detection: runs every frame, no memorization ---
        try:
            detected_lines, white_mask = detect_white_lane_lines(frame)
            lane_tracker.update(detected_lines)
        except Exception as e:
            print(f"\nWARNING: lane detection failed this frame ({e}), keeping previous lines.")
            white_mask = None

        # --- Vehicle detection: every frame ---
        vehicles = detect_qr_vehicles(frame)

        lane_counts = [0, 0, 0]
        for v in vehicles:
            lane_idx = lane_tracker.get_lane_for_point(v["center_x"], v["center_y"])
            lane_counts[lane_idx] += 1

        # FPS calc
        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = 1.0 / dt
        prev_time = now

        output = draw_overlay(
            frame.copy(), lane_tracker, vehicles, lane_counts, fps,
            white_mask=white_mask, show_mask=show_mask,
        )
        cv2.imshow("Lane Detection + Vehicle Counter", output)

        print(
            f"\rLane 1: {lane_counts[0]} | Lane 2: {lane_counts[1]} | "
            f"Lane 3: {lane_counts[2]} | Total: {sum(lane_counts)}    ",
            end="",
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            show_mask = not show_mask

    cap.release()
    cv2.destroyAllWindows()
    print("\nStopped.")


if __name__ == "__main__":
    main()
