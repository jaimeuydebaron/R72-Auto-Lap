import cv2
import numpy as np
import os
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Index of the camera to open. 0 = first/default webcam, 1 = second camera, etc.
CAMERA_INDEX   = 0

# Minimum confidence score (0–1) for a detection to be kept.
# Higher values = fewer but more certain detections; lower = more detections but more false positives.
CONF_THRESHOLD = 0.4

# Non-Maximum Suppression overlap threshold (0–1).
# When two boxes overlap by more than this fraction of their union area, only the
# higher-confidence one is kept. Lower values are stricter (removes more overlapping boxes).
NMS_THRESHOLD  = 0.3

# Resolution (pixels) at which frames are fed into YOLO (square input).
# 416 is the standard YOLOv4-tiny size — fast and reasonably accurate.
# Multiples of 32 only (e.g. 320, 416, 608). Larger = slower but better for small/distant people.
DETECTION_SIZE = 416

# COCO dataset class index for "person". Do not change.
_PERSON_CLASS  = 0

# ---------------------------------------------------------------------------
# Finish line config
# ---------------------------------------------------------------------------

# Starting position of the finish line as a fraction (0.0–1.0) of the frame dimension.
# 0.5 = centre of the frame. Drag with the mouse to reposition at runtime.
LINE_POS = 0.5

# Orientation of the finish line: 'vertical' (a vertical line people walk through
# left/right) or 'horizontal' (a horizontal line people walk through top/bottom).
LINE_ORIENTATION = "vertical"

# Which crossing direction counts as a lap.
# For a vertical line:   'left_to_right'  or  'right_to_left'
# For a horizontal line: 'top_to_bottom'  or  'bottom_to_top'
CROSSING_DIRECTION = "left_to_right"

# How many consecutive frames a person can go undetected before their tracking
# ID is discarded. Increase if people are often temporarily occluded.
MAX_DISAPPEARED = 15

# Minimum number of frames that must pass before the same person ID can
# trigger a second lap.  At 30 fps, 60 frames ≈ 2 seconds.
# Increase if double-counts still occur; decrease if fast runners are missed.
LAP_COOLDOWN_FRAMES = 60

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CALIB_DIR = os.path.join(BASE_DIR, "GoPro-Calibration")

YOLO_CFG     = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")
YOLO_WEIGHTS = os.path.join(MODEL_DIR, "yolov4-tiny.weights")
COCO_NAMES   = os.path.join(MODEL_DIR, "coco.names")
CAM_MTX_FILE = os.path.join(CALIB_DIR, "camera_matrix.npy")
DIST_FILE    = os.path.join(CALIB_DIR, "distortion_coeff.npy")


# ---------------------------------------------------------------------------
# Centroid Tracker
# ---------------------------------------------------------------------------
class CentroidTracker:
    """
    Assigns persistent integer IDs to detected objects across frames.

    Matching is done by nearest Euclidean distance between the centroids of
    existing tracked objects and newly detected centroids.  If a tracked object
    has no match for MAX_DISAPPEARED consecutive frames its ID is dropped.
    """

    def __init__(self, max_disappeared: int = MAX_DISAPPEARED):
        self.next_id      = 0
        self.objects      = OrderedDict()   # {id: (cx, cy)}
        self.disappeared  = OrderedDict()   # {id: frames_missing}
        self.max_disappeared = max_disappeared

    def _register(self, cx: int, cy: int):
        self.objects[self.next_id]     = (cx, cy)
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, oid: int):
        del self.objects[oid]
        del self.disappeared[oid]

    def update(self, detections: list) -> OrderedDict:
        """
        Parameters
        ----------
        detections : list of (x1, y1, x2, y2, conf) bounding boxes

        Returns
        -------
        OrderedDict {id: (cx, cy)} of currently tracked objects
        """
        # Compute centroids from bounding boxes
        centroids = [(int((x1 + x2) / 2), int((y1 + y2) / 2))
                     for x1, y1, x2, y2, _ in detections]

        if not centroids:
            # No detections — mark all existing objects as disappeared
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)
            return self.objects

        if not self.objects:
            # No existing tracks — register every detection as new
            for cx, cy in centroids:
                self._register(cx, cy)
            return self.objects

        # Match new centroids to existing tracks by minimum distance
        obj_ids    = list(self.objects.keys())
        obj_cents  = list(self.objects.values())

        # Build distance matrix: rows = existing tracks, cols = new centroids
        D = np.linalg.norm(
            np.array(obj_cents)[:, np.newaxis] - np.array(centroids)[np.newaxis, :],
            axis=2
        )

        # Greedy matching: repeatedly pick the smallest distance
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        matched_rows, matched_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in matched_rows or c in matched_cols:
                continue
            oid = obj_ids[r]
            self.objects[oid]    = centroids[c]
            self.disappeared[oid] = 0
            matched_rows.add(r)
            matched_cols.add(c)

        # Unmatched tracks — increment disappeared counter
        for r in range(len(obj_ids)):
            if r not in matched_rows:
                oid = obj_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self._deregister(oid)

        # Unmatched detections — register as new tracks
        for c in range(len(centroids)):
            if c not in matched_cols:
                self.register(*centroids[c])

        return self.objects

    # Alias so both spellings work
    def register(self, cx, cy):
        self._register(cx, cy)


# ---------------------------------------------------------------------------
# Lap Counter
# ---------------------------------------------------------------------------
class LapCounter:
    """
    Counts how many times a tracked person crosses the finish line in the
    configured direction.

    For a vertical line, 'side' is determined by whether the centroid x is
    left (-1) or right (+1) of the line.
    For a horizontal line, 'side' is determined by whether the centroid y is
    above (-1) or below (+1) the line.
    A lap is counted when the side flips in the allowed direction.

    A per-ID cooldown (LAP_COOLDOWN_FRAMES) prevents the same person from
    registering more than one lap until enough frames have elapsed, guarding
    against jitter near the line causing spurious double-counts.
    """

    def __init__(self, cooldown: int = LAP_COOLDOWN_FRAMES):
        self.total_laps      = 0
        self.cooldown        = cooldown
        self._prev_side      = {}   # {id: side}  where side ∈ {-1, +1}
        self._cooldown_left  = {}   # {id: frames_remaining_in_cooldown}

    def _side(self, cx: int, cy: int, line_px: int, orientation: str) -> int:
        if orientation == "vertical":
            return 1 if cx >= line_px else -1
        else:
            return 1 if cy >= line_px else -1

    def _counts_as_lap(self, prev: int, curr: int, direction: str) -> bool:
        # direction encodes which transition (+1→-1 or -1→+1) is a lap
        if direction in ("left_to_right", "top_to_bottom"):
            return prev == -1 and curr == 1
        else:  # right_to_left or bottom_to_top
            return prev == 1 and curr == -1

    def update(self, tracked: OrderedDict, line_px: int,
               orientation: str, direction: str):
        """
        Called every frame with the latest tracked centroids.

        Parameters
        ----------
        tracked     : {id: (cx, cy)} from CentroidTracker
        line_px     : finish line position in pixels
        orientation : 'vertical' or 'horizontal'
        direction   : crossing direction string
        """
        current_ids = set(tracked.keys())

        for oid, (cx, cy) in tracked.items():
            # Tick down any active cooldown for this ID
            if self._cooldown_left.get(oid, 0) > 0:
                self._cooldown_left[oid] -= 1

            side = self._side(cx, cy, line_px, orientation)

            if oid in self._prev_side:
                on_cooldown = self._cooldown_left.get(oid, 0) > 0
                if not on_cooldown and self._counts_as_lap(self._prev_side[oid], side, direction):
                    self.total_laps += 1
                    self._cooldown_left[oid] = self.cooldown
                    print(f"[LAP] Total laps: {self.total_laps}  (person {oid})")

            self._prev_side[oid] = side

        # Clean up IDs that are no longer tracked
        for oid in list(self._prev_side):
            if oid not in current_ids:
                del self._prev_side[oid]
                self._cooldown_left.pop(oid, None)

    def reset(self):
        self.total_laps = 0
        self._prev_side.clear()
        self._cooldown_left.clear()
        print("[INFO] Lap count reset.")


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------
def load_calibration():
    cam  = np.loadtxt(CAM_MTX_FILE).reshape(3, 3)
    dist = np.loadtxt(DIST_FILE).reshape(1, -1)
    print("[INFO] Camera matrix loaded.")
    print(cam)
    print("[INFO] Distortion coeffs:", dist)
    return cam, dist


def build_maps(cam, dist, fw, fh):
    opt, roi = cv2.getOptimalNewCameraMatrix(cam, dist, (fw, fh), alpha=0, newImgSize=(fw, fh))
    m1, m2   = cv2.initUndistortRectifyMap(cam, dist, None, opt, (fw, fh), cv2.CV_16SC2)
    print("[INFO] Undistortion maps ready.  ROI:", roi)
    return m1, m2, roi


def undistort(frame, m1, m2, roi):
    out      = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)
    x, y, w, h = roi
    return out[y : y + h, x : x + w]


# ---------------------------------------------------------------------------
# YOLO helpers
# ---------------------------------------------------------------------------
def load_yolo():
    for p in (YOLO_CFG, YOLO_WEIGHTS, COCO_NAMES):
        if not os.path.exists(p):
            raise SystemExit(f"[ERROR] Missing model file: {p}")
    print("[INFO] Loading YOLOv4-tiny …")
    net = cv2.dnn.readNetFromDarknet(YOLO_CFG, YOLO_WEIGHTS)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    layers     = net.getLayerNames()
    out_layers = [layers[i - 1] for i in np.array(net.getUnconnectedOutLayers()).flatten()]
    print("[INFO] Model loaded.")
    return net, out_layers


def detect(frame, net, out_layers, conf_thr):
    fh, fw = frame.shape[:2]
    blob   = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (DETECTION_SIZE, DETECTION_SIZE), swapRB=True, crop=False
    )
    net.setInput(blob)
    outputs = net.forward(out_layers)

    boxes, confs = [], []
    for output in outputs:
        for det in output:
            scores = det[5:]
            cid    = int(np.argmax(scores))
            c      = float(scores[cid])
            if cid != _PERSON_CLASS or c < conf_thr:
                continue
            cx, cy, bw, bh = det[0:4]
            x = int((cx - bw / 2) * fw)
            y = int((cy - bh / 2) * fh)
            boxes.append([x, y, int(bw * fw), int(bh * fh)])
            confs.append(c)

    results = []
    if boxes:
        idx = cv2.dnn.NMSBoxes(boxes, confs, conf_thr, NMS_THRESHOLD)
        for i in np.array(idx).flatten():
            x, y, w, h = boxes[i]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(fw - 1, x + w)
            y2 = min(fh - 1, y + h)
            results.append((x1, y1, x2, y2, confs[i]))
    return results


# ---------------------------------------------------------------------------
# Drawing / HUD
# ---------------------------------------------------------------------------
def draw(frame, dets, tracked, conf, paused,
         line_px, orientation, direction, laps):
    H, W = frame.shape[:2]

    # --- Finish line ---
    arrow_label = {"left_to_right": "→", "right_to_left": "←",
                   "top_to_bottom": "↓", "bottom_to_top": "↑"}.get(direction, "?")
    if orientation == "vertical":
        cv2.line(frame, (line_px, 0), (line_px, H), (0, 255, 80), 2)
        cv2.putText(frame, f"FINISH  {arrow_label}", (line_px + 6, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 80), 2, cv2.LINE_AA)
    else:
        cv2.line(frame, (0, line_px), (W, line_px), (0, 255, 80), 2)
        cv2.putText(frame, f"FINISH  {arrow_label}", (8, line_px - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 80), 2, cv2.LINE_AA)

    # --- Bounding boxes and centroids ---
    # Build a reverse lookup: centroid → id, for labelling boxes
    cent_to_id = {v: k for k, v in tracked.items()}

    for x1, y1, x2, y2, c in dets:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        oid = cent_to_id.get((cx, cy), None)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.circle(frame, (cx, cy), 5, (0, 200, 255), -1)

        lbl         = f"#{oid}  {c:.0%}" if oid is not None else f"person {c:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 200, 255), -1)
        cv2.putText(frame, lbl, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # --- HUD panel (top-left) ---
    cv2.rectangle(frame, (0, 0), (400, 88), (0, 0, 0), -1)
    cv2.putText(frame, f"Laps: {laps}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 80), 2)
    cv2.putText(frame, f"People: {len(dets)}    Conf: {conf:.2f}  (+/-)", (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    cv2.putText(frame,
                "q=quit  p=pause  o=flip  r=reverse  0=reset laps  drag=move line",
                (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    cv2.putText(frame,
                f"Line: {orientation}  Dir: {direction}",
                (8, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 200, 100), 1)

    if paused:
        cv2.putText(frame, "PAUSED", (W // 2 - 60, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    cam, dist = load_calibration()

    print(f"[INFO] Opening camera {CAMERA_INDEX} …")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open camera {CAMERA_INDEX}.")

    ret, first = cap.read()
    if not ret:
        raise SystemExit("[ERROR] Cannot read first frame from camera.")

    fh, fw      = first.shape[:2]
    m1, m2, roi = build_maps(cam, dist, fw, fh)
    net, out_layers = load_yolo()

    # After undistortion the frame may be slightly smaller — get its real size
    ud_first     = undistort(first, m1, m2, roi)
    ud_h, ud_w   = ud_first.shape[:2]

    # --- Mutable state (captured by mouse callback via list/dict) ---
    state = {
        "conf":        CONF_THRESHOLD,
        "paused":      False,
        "orientation": LINE_ORIENTATION,
        "direction":   CROSSING_DIRECTION,
        "line_pos":    LINE_POS,     # fraction 0–1
        "dragging":    False,
    }

    tracker    = CentroidTracker(MAX_DISAPPEARED)
    lap_counter = LapCounter()

    # --- Mouse callback — drag the finish line ---
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False
        if state["dragging"]:
            if state["orientation"] == "vertical":
                state["line_pos"] = max(0.01, min(0.99, x / ud_w))
            else:
                state["line_pos"] = max(0.01, min(0.99, y / ud_h))

    WIN = "R72 - Lap Counter"
    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    print("[INFO] Running.")
    print("       q/ESC=quit   p=pause   +/-=confidence")
    print("       o=toggle orientation   r=reverse direction   0=reset laps")
    print("       Left-click drag on window to reposition finish line")

    frame = first   # seed so variable exists before loop

    while True:
        if not state["paused"]:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Camera read failed — stopping.")
                break

        ud   = undistort(frame, m1, m2, roi)
        dets = detect(ud, net, out_layers, state["conf"])

        # Update centroid tracker and lap counter
        tracked = tracker.update(dets)

        orientation = state["orientation"]
        direction   = state["direction"]
        line_px     = int(state["line_pos"] * (ud_w if orientation == "vertical" else ud_h))

        lap_counter.update(tracked, line_px, orientation, direction)

        display = draw(
            ud.copy(), dets, tracked,
            state["conf"], state["paused"],
            line_px, orientation, direction,
            lap_counter.total_laps,
        )
        cv2.imshow(WIN, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):                   # q / ESC — quit
            break
        elif key == ord("p"):                        # p — pause
            state["paused"] = not state["paused"]
            print("[INFO]", "Paused." if state["paused"] else "Resumed.")
        elif key in (ord("+"), ord("=")):            # + — raise confidence
            state["conf"] = min(0.95, round(state["conf"] + 0.05, 2))
            print(f"[INFO] Confidence threshold: {state['conf']:.2f}")
        elif key == ord("-"):                        # - — lower confidence
            state["conf"] = max(0.05, round(state["conf"] - 0.05, 2))
            print(f"[INFO] Confidence threshold: {state['conf']:.2f}")
        elif key == ord("o"):                        # o — toggle orientation
            if state["orientation"] == "vertical":
                state["orientation"] = "horizontal"
                # Keep direction sensible when flipping axis
                if state["direction"] in ("left_to_right", "right_to_left"):
                    state["direction"] = "top_to_bottom"
            else:
                state["orientation"] = "vertical"
                if state["direction"] in ("top_to_bottom", "bottom_to_top"):
                    state["direction"] = "left_to_right"
            print(f"[INFO] Line: {state['orientation']}  Direction: {state['direction']}")
        elif key == ord("r"):                        # r — reverse crossing direction
            flip = {
                "left_to_right": "right_to_left",
                "right_to_left": "left_to_right",
                "top_to_bottom": "bottom_to_top",
                "bottom_to_top": "top_to_bottom",
            }
            state["direction"] = flip[state["direction"]]
            print(f"[INFO] Crossing direction: {state['direction']}")
        elif key == ord("0"):                        # 0 — reset lap count
            lap_counter.reset()

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Done.  Final lap count: {lap_counter.total_laps}")


if __name__ == "__main__":
    main()