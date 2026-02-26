# =============================================================================
# R72 Automatic Lap Counter — Annotated Version
# =============================================================================
# This file is identical to main.py but every line/block has an explanation.
# Run main.py for actual use; read this file to understand how it works.
# =============================================================================

import cv2          # OpenCV — handles camera capture, image processing, DNN inference
import numpy as np  # NumPy — fast array maths used throughout (matrix ops, argmax, etc.)
import os           # Standard library — used to build file paths relative to this script

# ---------------------------------------------------------------------------
# Config — edit these values to tune the system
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
# File paths — derived automatically from the location of this script
# ---------------------------------------------------------------------------

# Absolute path to the folder containing this script, regardless of where Python
# is launched from.  Everything else is built relative to this so the script
# works on any machine without editing paths.
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))

# Subfolder that contains the YOLO model files
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Subfolder that contains the GoPro lens calibration files
CALIB_DIR = os.path.join(BASE_DIR, "GoPro-Calibration")

# YOLOv4-tiny network architecture description (text file)
YOLO_CFG     = os.path.join(MODEL_DIR, "yolov4-tiny.cfg")

# YOLOv4-tiny pre-trained weights (binary, ~23 MB)
YOLO_WEIGHTS = os.path.join(MODEL_DIR, "yolov4-tiny.weights")

# List of 80 COCO class names, one per line — lets us confirm class 0 = "person"
COCO_NAMES   = os.path.join(MODEL_DIR, "coco.names")

# GoPro intrinsic camera matrix (3×3) stored as plain text
CAM_MTX_FILE = os.path.join(CALIB_DIR, "camera_matrix.npy")

# GoPro distortion coefficients (1×5) stored as plain text
DIST_FILE    = os.path.join(CALIB_DIR, "distortion_coeff.npy")


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------

def load_calibration():
    """
    Read the GoPro calibration files and return them as NumPy arrays.

    The files are named .npy but were saved as plain text (not binary NumPy
    format), so we use np.loadtxt() instead of np.load().

    Returns
    -------
    cam  : (3,3) float64 — intrinsic camera matrix
               [ fx  0  cx ]
               [  0 fy  cy ]      fx/fy = focal lengths in pixels
               [  0  0   1 ]      cx/cy = optical centre (principal point)

    dist : (1,5) float64 — distortion coefficients [k1, k2, p1, p2, k3]
               k1/k2/k3 = radial distortion  (GoPro fish-eye barrel distortion)
               p1/p2    = tangential distortion (lens not perfectly centred)
    """
    cam  = np.loadtxt(CAM_MTX_FILE).reshape(3, 3)   # load 9 values, reshape to 3×3
    dist = np.loadtxt(DIST_FILE).reshape(1, -1)      # load coefficients, force to 2-D row
    print("[INFO] Camera matrix loaded.")
    print(cam)
    print("[INFO] Distortion coeffs:", dist)
    return cam, dist


def build_maps(cam, dist, fw, fh):
    """
    Pre-compute the pixel remapping tables needed to undistort every frame.
    Doing this once upfront is much faster than recomputing per frame.

    Parameters
    ----------
    cam, dist : outputs of load_calibration()
    fw, fh    : frame width and height in pixels (from the first captured frame)

    How it works
    ------------
    1. getOptimalNewCameraMatrix — derives a new "ideal" pinhole camera matrix
       for the undistorted output image.
       alpha=0  →  crop so that NO black border pixels appear in the result.
       Returns the new matrix (opt) and a valid-pixel rectangle (roi).

    2. initUndistortRectifyMap — builds two lookup tables (m1, m2) the same
       size as the frame.  For each output pixel, they store the (x, y)
       coordinates of where that pixel should be sampled from in the original
       distorted frame.  CV_16SC2 stores the map as 16-bit signed integers
       (2 channels: x offset and y offset), which is the fastest format for
       cv2.remap().
    """
    opt, roi = cv2.getOptimalNewCameraMatrix(cam, dist, (fw, fh), alpha=0, newImgSize=(fw, fh))
    m1, m2   = cv2.initUndistortRectifyMap(cam, dist, None, opt, (fw, fh), cv2.CV_16SC2)
    print("[INFO] Undistortion maps ready.  ROI:", roi)
    return m1, m2, roi


def undistort(frame, m1, m2, roi):
    """
    Apply the pre-computed maps to remove GoPro lens distortion from one frame.

    Steps
    -----
    1. cv2.remap — performs the actual pixel remapping using the lookup tables.
       INTER_LINEAR bilinearly interpolates between neighbouring pixels so
       the output is smooth rather than blocky.

    2. Crop to roi — slices away the thin black edge that can remain outside the
       valid region after remapping (alpha=0 already minimises this but a small
       strip can survive on some resolutions).
    """
    out        = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR)
    x, y, w, h = roi
    return out[y : y + h, x : x + w]   # NumPy array slice — crops valid region


# ---------------------------------------------------------------------------
# YOLO helpers
# ---------------------------------------------------------------------------

def load_yolo():
    """
    Load the YOLOv4-tiny neural network from disk using OpenCV's DNN module.

    YOLOv4-tiny is a lightweight real-time object detector trained on COCO
    (80 categories).  It outputs bounding boxes + class probabilities.
    We only ever use class 0 = "person".

    Steps
    -----
    1. Check all three required files exist before attempting to load.
    2. readNetFromDarknet — parses the .cfg (architecture) and .weights
       (trained parameters) files into an OpenCV Net object.
    3. setPreferableBackend / Target — instructs OpenCV to use its own
       CPU-optimised backend (no GPU required).
    4. getUnconnectedOutLayers — finds the output layer names.  YOLOv4-tiny
       has two output heads at different scales; we need predictions from both
       to catch people at different sizes in the frame.

    Returns
    -------
    net        : cv2.dnn.Net   — the loaded neural network
    out_layers : list[str]     — names of the two YOLO output layers
    """
    for p in (YOLO_CFG, YOLO_WEIGHTS, COCO_NAMES):
        if not os.path.exists(p):
            raise SystemExit(f"[ERROR] Missing model file: {p}")

    print("[INFO] Loading YOLOv4-tiny …")
    net = cv2.dnn.readNetFromDarknet(YOLO_CFG, YOLO_WEIGHTS)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layers     = net.getLayerNames()   # names of every layer in the network

    # getUnconnectedOutLayers() returns 1-based indices → subtract 1 to index layers[]
    out_layers = [layers[i - 1] for i in np.array(net.getUnconnectedOutLayers()).flatten()]

    print("[INFO] Model loaded.")
    return net, out_layers


def detect(frame, net, out_layers, conf_thr):
    """
    Run YOLOv4-tiny on one frame and return bounding boxes for detected people.

    Parameters
    ----------
    frame     : undistorted BGR frame
    net       : loaded YOLO network from load_yolo()
    out_layers: output layer names from load_yolo()
    conf_thr  : minimum confidence — detections below this are thrown away

    Step-by-step
    ------------
    1. blobFromImage — converts the frame into the 4-D floating-point tensor
       that YOLO expects as input:
         • 1/255.0   : normalise pixel values from [0, 255] → [0.0, 1.0]
         • 416×416   : resize to the network's expected square input size
         • swapRB    : convert BGR (OpenCV) → RGB (what YOLO was trained on)
         • crop=False: letterbox the image to preserve aspect ratio with padding

    2. net.forward — runs the full forward pass and returns predictions from
       both output layers as a list of arrays.

    3. Parse raw detections — each row from the network output is:
           [cx, cy, bw, bh, objectness, p0, p1, …, p79]
       Values are normalised (0–1) relative to the input size.
         • cx, cy = box centre as a fraction of image width/height
         • bw, bh = box width/height as a fraction of image size
         • p0–p79 = class probabilities for all 80 COCO classes
       We take argmax of class probabilities to decide what the model "sees",
       then skip anything that isn't class 0 (person) or is below conf_thr.

    4. Convert normalised coords → pixel top-left corner and pixel size.

    5. NMSBoxes — Non-Maximum Suppression.  When several overlapping boxes all
       claim to contain the same person, keep only the highest-confidence one.
       NMS_THRESHOLD sets how much Intersection-over-Union (IoU) is allowed
       before a lower-confidence duplicate is suppressed.

    6. Clamp all coordinates to the frame boundary so nothing goes out of range.

    Returns
    -------
    list of (x1, y1, x2, y2, confidence)
    One tuple per surviving detection, in top-left / bottom-right pixels.
    """
    fh, fw = frame.shape[:2]   # frame height and width in pixels

    # --- 1. Prepare input blob ---
    blob = cv2.dnn.blobFromImage(
        frame, 1 / 255.0, (DETECTION_SIZE, DETECTION_SIZE), swapRB=True, crop=False
    )
    net.setInput(blob)

    # --- 2. Forward pass ---
    outputs = net.forward(out_layers)   # list of 2 arrays (large-scale + small-scale heads)

    boxes, confs = [], []

    # --- 3. Parse raw detections ---
    for output in outputs:           # iterate over both output scale heads
        for det in output:           # each row is one candidate bounding box
            scores = det[5:]                      # class probability scores
            cid    = int(np.argmax(scores))       # which class scored highest
            c      = float(scores[cid])           # that class's confidence value

            if cid != _PERSON_CLASS or c < conf_thr:
                continue   # skip non-persons and low-confidence detections

            # --- 4. Normalised → pixel coordinates ---
            cx, cy, bw, bh = det[0:4]            # centre x/y and box w/h (0–1 range)
            x = int((cx - bw / 2) * fw)          # pixel left edge
            y = int((cy - bh / 2) * fh)          # pixel top edge
            boxes.append([x, y, int(bw * fw), int(bh * fh)])
            confs.append(c)

    results = []
    if boxes:
        # --- 5. Non-Maximum Suppression ---
        # Returns indices of boxes to KEEP; redundant overlapping boxes are removed
        idx = cv2.dnn.NMSBoxes(boxes, confs, conf_thr, NMS_THRESHOLD)
        for i in np.array(idx).flatten():
            x, y, w, h = boxes[i]
            # --- 6. Clamp to frame edges ---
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
    """
    Overlay bounding boxes and a heads-up display (HUD) onto the frame.

    Parameters
    ----------
    frame  : undistorted BGR frame (a .copy() is passed in so the original
             is not modified — lets the caller keep the clean frame if needed)
    dets   : list of (x1, y1, x2, y2, confidence) from detect()
    conf   : current confidence threshold value (shown in the HUD)
    paused : whether playback is paused (shows a "PAUSED" overlay if True)

    Per-detection drawing
    ---------------------
    • Orange rectangle (BGR 0, 200, 255) around each person bounding box.
    • Small filled orange circle at the centroid (midpoint of the box).
    • Filled label background sized exactly to fit the text, drawn just above
      the box top edge.  getTextSize() measures the text first so the rectangle
      is always the right size.
    • Black label text "person XX%" drawn on top of the orange background.

    HUD (top-left corner)
    ----------------------
    • Solid black rectangle as a background panel so text is readable on any
      background colour.
    • Line 1: current people count.
    • Line 2: current confidence threshold + reminder to use +/-.
    • Line 3: keyboard shortcut hint.

    Paused overlay
    --------------
    • Large red "PAUSED" centred on the frame while stream is paused.
    """
    H, W = frame.shape[:2]   # needed to centre the PAUSED text

    for x1, y1, x2, y2, c in dets:
        # Orange bounding box; thickness=2 pixels
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)

        # Filled dot at the centroid of the bounding box
        cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 5, (0, 200, 255), -1)

        # Build label string and measure its rendered pixel size
        lbl           = f"person {c:.0%}"                            # e.g. "person 87%"
        (tw, th), _   = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

        # Filled orange background rectangle — sits just above the top edge of the box
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 200, 255), -1)

        # Black text on the orange background (anti-aliased with LINE_AA)
        cv2.putText(frame, lbl, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # --- HUD panel ---
    cv2.rectangle(frame, (0, 0), (360, 72), (0, 0, 0), -1)   # solid black background

    cv2.putText(frame, f"People: {len(dets)}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 1)

    cv2.putText(frame, f"Conf: {conf:.2f}  (+/- to adjust)", (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    cv2.putText(frame, "q=quit   p=pause   +/-=conf", (8, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

    # Large red "PAUSED" centred on the frame
    if paused:
        cv2.putText(frame, "PAUSED", (W // 2 - 60, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 3, cv2.LINE_AA)

    return frame   # return is convenient so caller can chain: display = draw(...)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """
    Entry point — initialises all resources then runs the capture/display loop.

    Startup sequence
    ----------------
    1. load_calibration()  — read GoPro camera matrix and distortion coeffs.
    2. VideoCapture(0)     — open the default webcam.
    3. cap.read()          — grab one frame to discover the camera resolution.
    4. build_maps()        — pre-compute undistort lookup tables for that resolution.
    5. load_yolo()         — load the neural network weights into memory.
    6. Enter the main loop.

    Per-frame loop
    --------------
    • Read a new frame (skipped while paused so the last frame stays on screen).
    • undistort()  — remap pixels to remove GoPro barrel distortion.
    • detect()     — run YOLO, get person bounding boxes.
    • draw()       — overlay boxes and HUD onto a copy of the frame.
    • imshow()     — push the annotated frame to the display window.
    • waitKey(1)   — process OS events; returns the key code of any key pressed,
                     or -1 if no key was pressed within the 1 ms wait.
      & 0xFF        — mask to 8 bits; ensures consistent key codes across platforms.

    Keyboard controls
    -----------------
    q / ESC : quit the loop and exit the program
    p       : toggle pause — holds the last frame on screen; detection still runs
    + / =   : raise confidence threshold by 0.05 (max 0.95)
    -       : lower confidence threshold by 0.05 (min 0.05)

    Cleanup
    -------
    cap.release()         — frees the camera device so other applications can use it
    cv2.destroyAllWindows — closes all OpenCV windows cleanly
    """
    # --- Startup ---
    cam, dist = load_calibration()

    print(f"[INFO] Opening camera {CAMERA_INDEX} …")
    cap = cv2.VideoCapture(CAMERA_INDEX)   # 0 = default/first webcam
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open camera {CAMERA_INDEX}.")

    # Read the first frame to find out the camera's actual resolution
    ret, first = cap.read()
    if not ret:
        raise SystemExit("[ERROR] Cannot read first frame from camera.")

    fh, fw      = first.shape[:2]                  # height, width of every frame
    m1, m2, roi = build_maps(cam, dist, fw, fh)    # build undistort maps once
    net, out_layers = load_yolo()                  # load YOLO once

    conf   = CONF_THRESHOLD    # current threshold — can be adjusted at runtime
    paused = False
    frame  = first             # seed variable so it's defined before the loop

    cv2.namedWindow("R72 - Person Detection")
    print("[INFO] Running.  q=quit   p=pause   +/-=confidence threshold")

    # --- Main loop ---
    while True:
        if not paused:
            ret, frame = cap.read()      # grab the next camera frame
            if not ret:
                print("[INFO] Camera read failed — stopping.")
                break                    # exit loop if camera disconnects

        ud      = undistort(frame, m1, m2, roi)       # correct lens distortion
        dets    = detect(ud, net, out_layers, conf)   # run person detection
        display = draw(ud.copy(), dets, conf, paused) # annotate a copy of the frame
        cv2.imshow("R72 - Person Detection", display) # show on screen

        key = cv2.waitKey(1) & 0xFF   # wait 1 ms; & 0xFF = keep lowest 8 bits only

        if key in (ord("q"), 27):           # 'q' or ESC key code 27
            break
        elif key == ord("p"):              # 'p' — toggle pause
            paused = not paused
            print("[INFO]", "Paused." if paused else "Resumed.")
        elif key in (ord("+"), ord("=")):  # '+' or '=' (same physical key, no Shift needed)
            conf = min(0.95, round(conf + 0.05, 2))
            print(f"[INFO] Confidence threshold: {conf:.2f}")
        elif key == ord("-"):              # '-' — lower threshold
            conf = max(0.05, round(conf - 0.05, 2))
            print(f"[INFO] Confidence threshold: {conf:.2f}")

    # --- Cleanup ---
    cap.release()             # release the webcam
    cv2.destroyAllWindows()   # close all OpenCV windows
    print("[INFO] Done.")


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------
# Only call main() when this file is run directly (e.g. `python main.py`).
# If it were imported as a module, main() would NOT be called automatically.
if __name__ == "__main__":
    main()
