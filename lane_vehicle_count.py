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

# How often (in frames) to re-run lane detection. Lanes shouldn't move much,
# so we re-detect periodically and smooth the result instead of every frame.
LANE_REDETECT_INTERVAL = 15

# Hough / white-line detection tuning
WHITE_S_MAX = 80          # max saturation to be considered "white"
WHITE_V_MIN = 150         # min brightness to be considered "white"
HOUGH_THRESHOLD = 40
HOUGH_MIN_LINE_LEN_FRAC = 0.15   # fraction of frame height
HOUGH_MAX_LINE_GAP = 80
MAX_LINE_ANGLE_FROM_VERTICAL = 35  # degrees; road divider lines are near-vertical
                                   # but perspective can tilt them noticeably
WHITE_MASK_CLOSE_KERNEL = 15      # bridges dashed/occluded segments of the line
WHITE_MASK_CLOSE_ITERATIONS = 3

# Smoothing factor for lane boundary line params (exponential moving average)
SMOOTHING_ALPHA = 0.2


# ---------------------------------------------------------------------------
# LANE DETECTION
# ---------------------------------------------------------------------------
def detect_white_lane_lines(frame):
    """
    Detect near-vertical white divider lines in the frame.

    Lines are fit in the form x = m*y + b (parametrized by y since divider
    lines are near-vertical; a normal y=mx+b form breaks down for vertical
    lines). This lets each divider follow the road's perspective/tilt
    instead of being collapsed to one fixed x-position for the whole frame.

    Returns a sorted list of up to 2 (m, b) tuples, or [] if none found.
    """
    h, w = frame.shape[:2]

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # White = low saturation, high value
    lower_white = np.array([0, 0, WHITE_V_MIN])
    upper_white = np.array([180, WHITE_S_MAX, 255])
    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Bridge dashed/broken segments (line often gets occluded by cube shadows,
    # cube edges, or camera noise) using a fairly large closing kernel.
    kernel = np.ones((WHITE_MASK_CLOSE_KERNEL, WHITE_MASK_CLOSE_KERNEL), np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=WHITE_MASK_CLOSE_ITERATIONS
    )

    edges = cv2.Canny(mask, 50, 150)

    min_line_len = int(h * HOUGH_MIN_LINE_LEN_FRAC)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=min_line_len,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )

    if lines is None:
        return [], mask

    # Collect near-vertical segments as (m, b) in x = m*y + b form,
    # plus the y-midpoint (used later for clustering/positioning).
    candidates = []
    for line in lines:
        coords = np.asarray(line).reshape(-1)
        if coords.size != 4:
            continue
        x1, y1, x2, y2 = coords.astype(float)
        dx = x2 - x1
        dy = y2 - y1
        if dy == 0:
            continue  # perfectly horizontal, not a divider line
        angle = np.degrees(np.arctan2(dx, dy))  # angle from vertical
        if abs(angle) > MAX_LINE_ANGLE_FROM_VERTICAL:
            continue
        m = dx / dy          # x = m*y + b
        b = x1 - m * y1
        mid_y = (y1 + y2) / 2.0
        mid_x = m * mid_y + b
        length = np.hypot(dx, dy)
        candidates.append({"m": m, "b": b, "mid_x": mid_x, "length": length})

    if not candidates:
        return [], mask

    # Cluster candidates by their x-position at the frame's vertical middle,
    # since that's a stable reference point regardless of each segment's
    # own y-range.
    frame_mid_y = h / 2.0
    for c in candidates:
        c["ref_x"] = c["m"] * frame_mid_y + c["b"]

    candidates.sort(key=lambda c: c["ref_x"])
    clusters = [[candidates[0]]]
    cluster_gap_thresh = w * 0.06  # 6% of frame width

    for c in candidates[1:]:
        if c["ref_x"] - clusters[-1][-1]["ref_x"] <= cluster_gap_thresh:
            clusters[-1].append(c)
        else:
            clusters.append([c])

    # For each cluster, fuse into a single representative line by averaging
    # (weighted by segment length so longer/more confident detections count more).
    fused_lines = []
    for cluster in clusters:
        total_len = sum(c["length"] for c in cluster)
        m_avg = sum(c["m"] * c["length"] for c in cluster) / total_len
        b_avg = sum(c["b"] * c["length"] for c in cluster) / total_len
        fused_lines.append((m_avg, b_avg, total_len))

    # We expect exactly 2 divider lines for 3 lanes. If more than 2 clusters
    # found, keep the 2 with the most total supporting line length.
    if len(fused_lines) > 2:
        fused_lines = sorted(fused_lines, key=lambda t: -t[2])[:2]

    fused_lines = sorted(fused_lines, key=lambda t: t[0] * frame_mid_y + t[1])
    return [(m, b) for m, b, _ in fused_lines], mask


class LaneTracker:
    """Keeps smoothed lane divider lines (as x = m*y + b) across frames."""

    def __init__(self, frame_width, frame_height):
        self.w = frame_width
        self.h = frame_height
        # Fallback: even vertical thirds, used until real lines are detected
        self.lines = [
            (0.0, frame_width / 3.0),
            (0.0, frame_width * 2.0 / 3.0),
        ]
        self.initialized = False

    def update(self, detected_lines):
        if len(detected_lines) == 2:
            if not self.initialized:
                self.lines = detected_lines
                self.initialized = True
            else:
                new_lines = []
                for (m_new, b_new), (m_old, b_old) in zip(detected_lines, self.lines):
                    m = SMOOTHING_ALPHA * m_new + (1 - SMOOTHING_ALPHA) * m_old
                    b = SMOOTHING_ALPHA * b_new + (1 - SMOOTHING_ALPHA) * b_old
                    new_lines.append((m, b))
                self.lines = new_lines
        # else: keep previous smoothed lines (or fallback thirds)

    def boundary_x_at_y(self, line_idx, y):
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
def draw_overlay(frame, lane_tracker, vehicles, lane_counts, fps):
    h, w = frame.shape[:2]

    # Draw lane boundary lines as their true (possibly tilted) shape,
    # by plotting the line's x-position at the top and bottom of the frame.
    for i in range(2):
        x_top = int(lane_tracker.boundary_x_at_y(i, 0))
        x_bottom = int(lane_tracker.boundary_x_at_y(i, h))
        cv2.line(frame, (x_top, 0), (x_bottom, h), (0, 255, 255), 2)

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
        frame, f"FPS: {fps:.1f}", (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA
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
    frame_count = 0
    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to read frame, retrying...")
            time.sleep(0.5)
            continue

        h, w = frame.shape[:2]
        if lane_tracker is None:
            lane_tracker = LaneTracker(w, h)

        # Re-detect lane lines periodically
        if frame_count % LANE_REDETECT_INTERVAL == 0:
            try:
                detected_lines, white_mask = detect_white_lane_lines(frame)
                lane_tracker.update(detected_lines)
            except Exception as e:
                print(f"\nWARNING: lane detection failed this cycle ({e}), keeping previous boundaries.")

        # Detect vehicles every frame
        vehicles = detect_qr_vehicles(frame)

        # Count vehicles per lane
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

        # Draw + show
        output = draw_overlay(frame.copy(), lane_tracker, vehicles, lane_counts, fps)
        cv2.imshow("Lane Detection + Vehicle Counter", output)

        # Console log (live snapshot)
        print(
            f"\rLane 1: {lane_counts[0]} | Lane 2: {lane_counts[1]} | "
            f"Lane 3: {lane_counts[2]} | Total: {sum(lane_counts)}    ",
            end="",
        )

        frame_count += 1
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nStopped.")


if __name__ == "__main__":
    main()
