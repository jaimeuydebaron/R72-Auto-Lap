import cv2
import numpy as np
import os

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

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CALIB_DIR = os.path.join(BASE_DIR, "GoPro-Calibration")

YOLO_CFG     = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")
YOLO_WEIGHTS = os.path.join(MODEL_DIR, "yolov4-tiny.weights")
COCO_NAMES   = os.path.join(MODEL_DIR, "coco.names")
CAM_MTX_FILE = os.path.join(CALIB_DIR, "camera_matrix.npy")
DIST_FILE    = os.path.join(CALIB_DIR, "distortion_coeff.npy")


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
def draw(frame, dets, conf, paused):
    H, W = frame.shape[:2]

    for x1, y1, x2, y2, c in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)
        cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 5, (0, 200, 255), -1)
        lbl           = f"person {c:.0%}"
        (tw, th), _   = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 200, 255), -1)
        cv2.putText(frame, lbl, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # HUD background
    cv2.rectangle(frame, (0, 0), (360, 72), (0, 0, 0), -1)
    cv2.putText(frame, f"People: {len(dets)}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 1)
    cv2.putText(frame, f"Conf: {conf:.2f}  (+/- to adjust)", (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    cv2.putText(frame, "q=quit   p=pause   +/-=conf", (8, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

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

    fh, fw   = first.shape[:2]
    m1, m2, roi = build_maps(cam, dist, fw, fh)
    net, out_layers = load_yolo()

    conf   = CONF_THRESHOLD
    paused = False
    frame  = first        # show first frame while paused before loop runs

    cv2.namedWindow("R72 - Person Detection")
    print("[INFO] Running.  q=quit   p=pause   +/-=confidence threshold")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Camera read failed — stopping.")
                break

        ud      = undistort(frame, m1, m2, roi)
        dets    = detect(ud, net, out_layers, conf)
        display = draw(ud.copy(), dets, conf, paused)
        cv2.imshow("R72 - Person Detection", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):          # q or ESC
            break
        elif key == ord("p"):
            paused = not paused
            print("[INFO]", "Paused." if paused else "Resumed.")
        elif key in (ord("+"), ord("=")):
            conf = min(0.95, round(conf + 0.05, 2))
            print(f"[INFO] Confidence threshold: {conf:.2f}")
        elif key == ord("-"):
            conf = max(0.05, round(conf - 0.05, 2))
            print(f"[INFO] Confidence threshold: {conf:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")

if __name__ == "__main__":
    main()