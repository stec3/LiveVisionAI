"""LiveVisionAI - real-time object detection with YOLO.

Reads frames from a webcam (or a video file), runs them through a YOLO model
and displays the annotated video with boxes, labels and confidence scores.

Quick start:
    python main.py
    python main.py --watch person --conf 0.6
    python main.py --video demo.mp4 --classes "person,dog" --track

Keys while running:
    q / Esc   quit
    s         save an annotated screenshot to captures/
    + / -     raise or lower the confidence threshold on the fly
"""

import argparse
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO


WINDOW_NAME = "LiveVisionAI"
CAPTURES_DIR = "captures"
LOG_FILE = "sentinel_log.txt"

DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.5

CONF_STEP = 0.05
CONF_MIN = 0.05
CONF_MAX = 0.95

# Minimum seconds between two sentinel alerts, and how long the on-screen
# warning stays up.
ALERT_COOLDOWN = 10.0
ALERT_BANNER_SECONDS = 2.0

# Weight of the old value in the FPS moving average, to keep the number steady.
FPS_SMOOTHING = 0.9

HUD_COLOR = (0, 255, 255)   # BGR, not RGB
ALERT_COLOR = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    """Define and read the command line options."""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="LiveVisionAI - real-time object detection with YOLO",
        epilog="Keys: q quits, s saves a screenshot, + and - change the threshold.",
    )

    source = parser.add_mutually_exclusive_group()
    source.add_argument("--webcam", type=int, default=0,
                        help="camera index (0 = the default one)")
    source.add_argument("--video", type=str, default=None,
                        help="path to a video file to use instead of the webcam")

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"YOLO model to load (default: {DEFAULT_MODEL})")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help=f"starting confidence threshold, 0 to 1 (default: {DEFAULT_CONF})")
    parser.add_argument("--classes", type=str, default=None,
                        help='show only these classes, comma separated (e.g. "person,dog")')
    parser.add_argument("--watch", type=str, default=None,
                        help='object to watch for: turns on sentinel mode (e.g. "person")')
    parser.add_argument("--track", action="store_true",
                        help="follow each object across frames with a persistent ID")
    parser.add_argument("--device", type=str, default="auto",
                        help="where to run the model: auto, cpu, mps, cuda (default: auto)")

    return parser.parse_args()


def resolve_device(requested):
    """Turn --device auto into the device actually available."""
    if requested != "auto":
        return requested

    # torch is an ultralytics dependency, not a direct one: imported here
    # because this is the only place it is needed.
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"          # Apple Silicon GPU, via Metal
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def resolve_class_ids(model, classes_arg):
    """Turn "person,dog" into the list of numeric ids YOLO understands."""
    if not classes_arg:
        return None               # no filter: keep every class

    name_to_id = {name: cls_id for cls_id, name in model.names.items()}

    wanted, unknown = [], []
    for raw in classes_arg.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name in name_to_id:
            wanted.append(name_to_id[name])
        else:
            unknown.append(name)

    # Fail loudly: silently dropping a misspelled class would leave the user
    # staring at an empty screen with no idea why.
    if unknown:
        print(f"Unknown class names: {', '.join(unknown)}")
        print(f"Available classes: {', '.join(sorted(name_to_id))}")
        sys.exit(1)

    return wanted or None


def resolve_watch(model, watch_arg):
    """Check that the object to watch really is one of the 80 classes."""
    if not watch_arg:
        return None

    watch = watch_arg.strip().lower()
    if watch not in model.names.values():
        print(f"Unknown object to watch: {watch}")
        print(f"Available classes: {', '.join(sorted(model.names.values()))}")
        sys.exit(1)
    return watch


_color_cache = {}


def color_for_class(cls_id):
    """Return a distinct, stable color for each class.

    Hues are spread around the OpenCV wheel (0-179) with a step of 47, which is
    coprime with 180 and therefore gives all 80 classes a different hue.
    Saturation and value alternate so that near hues stay distinguishable.
    """
    if cls_id not in _color_cache:
        hue = int((cls_id * 47) % 180)
        saturation, value = (255, 255) if cls_id % 2 == 0 else (170, 210)
        pixel = np.uint8([[[hue, saturation, value]]])
        b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0][0]
        _color_cache[cls_id] = (int(b), int(g), int(r))
    return _color_cache[cls_id]


def draw_detection(frame, coords, text, color):
    """Draw one bounding box with its label on a filled tag."""
    x1, y1, x2, y2 = coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Measure the text first, so the tag behind it has the right size and the
    # label stays readable over any background.
    (text_w, text_h), baseline = cv2.getTextSize(text, FONT, 0.5, 1)

    top = max(y1 - text_h - baseline - 4, 0)   # clamp for boxes at the top edge
    cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, top + text_h + baseline + 4), color, -1)
    cv2.putText(frame, text, (x1 + 3, top + text_h + 2), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_hud(frame, counts, fps, conf, watch, tracking):
    """Draw the top-left panel with FPS, threshold and live counts."""
    lines = [f"FPS {fps:.1f}", f"conf {conf:.2f}"]
    if tracking:
        lines.append("tracking ON")
    if watch:
        lines.append(f"watching: {watch}")
    if counts:
        # Sorted by count, then alphabetically, so lines do not jump around.
        for label, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"{label}: {n}")
    else:
        lines.append("no objects")

    # OpenCV has no alpha channel: transparency means drawing on a copy and
    # blending the two images.
    panel_w, line_h = 260, 24
    panel_h = 12 + line_h * len(lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    y = 12 + line_h - 6
    for line in lines:
        cv2.putText(frame, line, (10, y), FONT, 0.55, HUD_COLOR, 1, cv2.LINE_AA)
        y += line_h


def draw_alert_banner(frame, watch):
    """Draw the red frame and alert text when sentinel mode triggers."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), ALERT_COLOR, 6)
    text = f"ALERT: {watch}"
    (text_w, _), _ = cv2.getTextSize(text, FONT, 1.0, 2)
    cv2.putText(frame, text, ((w - text_w) // 2, h - 30), FONT, 1.0, ALERT_COLOR, 2, cv2.LINE_AA)


def save_screenshot(frame, prefix="shot"):
    """Save the annotated frame to captures/ and return its path."""
    os.makedirs(CAPTURES_DIR, exist_ok=True)

    # Milliseconds in the name, so two shots in the same second do not collide.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = os.path.join(CAPTURES_DIR, f"{prefix}_{timestamp}.jpg")

    # imwrite reports failure by returning False, it does not raise.
    if cv2.imwrite(path, frame):
        print(f"Screenshot saved: {path}")
        return path

    print(f"Error: could not save {path}")
    return None


def log_event(message, path=None):
    """Append a timestamped line to the sentinel log file."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp} | {message} | {path or '-'}\n"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


def alert_sound():
    """Emit a terminal bell. No dependency, works everywhere sound is enabled."""
    print("\a", end="", flush=True)


def open_source(args):
    """Open the webcam or the video file and return (capture, description)."""
    if args.video:
        # VideoCapture does not complain about a missing file, it just fails to
        # open: check explicitly to give a useful message.
        if not os.path.exists(args.video):
            sys.exit(f"Error: video file '{args.video}' does not exist.")
        cap = cv2.VideoCapture(args.video)
        description = f"video '{args.video}'"
    else:
        cap = cv2.VideoCapture(args.webcam)
        description = f"webcam {args.webcam}"

    if not cap.isOpened():
        sys.exit(
            f"Error: could not open {description}.\n"
            "Common causes: the camera is in use by another app (Zoom, FaceTime, Photo Booth), "
            "the index is wrong (try --webcam 1), or the terminal has not been granted camera "
            "access in System Settings > Privacy & Security > Camera."
        )
    return cap, description


def window_was_closed():
    """True if the user closed the window with the X instead of pressing q."""
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run(model, cap, args, class_ids, device, watch):
    """Read frames until the user quits, detecting and drawing on each one."""
    conf = args.conf
    fps = 0.0
    previous_time = time.time()
    first_frame = True

    watch_was_present = False
    last_alert_time = 0.0
    alert_until = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break                 # camera lost, or video file ended

        # Confidence and class filtering happen inside the model rather than in
        # this loop. With --track the model also keeps state across frames.
        if args.track:
            results = model.track(frame, persist=True, conf=conf, classes=class_ids,
                                  device=device, verbose=False)
        else:
            results = model(frame, conf=conf, classes=class_ids,
                            device=device, verbose=False)

        counts = {}
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            score = float(box.conf[0])
            counts[label] = counts.get(label, 0) + 1

            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])

            text = f"{label} {score:.0%}"
            if args.track and box.id is not None:
                # id is None on the first frames, before the tracker locks on.
                text = f"#{int(box.id[0])} {text}"

            draw_detection(frame, (x1, y1, x2, y2), text, color_for_class(cls_id))

        now = time.time()

        # Sentinel: fire on the rising edge (absent, then present), and no more
        # often than the cooldown, since detection flickers at the frame edges.
        is_present = watch in counts if watch else False
        if is_present and not watch_was_present and now - last_alert_time >= ALERT_COOLDOWN:
            last_alert_time = now
            alert_until = now + ALERT_BANNER_SECONDS
            alert_sound()
            # Saved before the HUD and the banner, so the evidence stays clean.
            path = save_screenshot(frame, prefix=f"sentinel_{watch.replace(' ', '_')}")
            log_event(f"{watch} detected (x{counts[watch]})", path)
            print(f"[SENTINEL] {watch} detected at {datetime.now():%H:%M:%S}")
        watch_was_present = is_present

        instant_fps = 1.0 / max(now - previous_time, 1e-6)
        previous_time = now
        fps = instant_fps if first_frame else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * instant_fps
        first_frame = False

        draw_hud(frame, counts, fps, conf, watch, args.track)
        if now < alert_until:
            draw_alert_banner(frame, watch)

        cv2.imshow(WINDOW_NAME, frame)

        # waitKey also gives OpenCV the time to redraw the window: without it
        # the video never appears. & 0xFF strips platform-specific status bits.
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):          # 27 = Esc
            break
        elif key == ord("s"):
            save_screenshot(frame, prefix="shot")
        elif key in (ord("+"), ord("=")):  # "=" is + without shift
            conf = min(CONF_MAX, round(conf + CONF_STEP, 2))
            print(f"Confidence threshold: {conf:.2f}")
        elif key in (ord("-"), ord("_")):
            conf = max(CONF_MIN, round(conf - CONF_STEP, 2))
            print(f"Confidence threshold: {conf:.2f}")

        if window_was_closed():
            break


def main():
    args = parse_args()

    if not 0.0 < args.conf <= 1.0:
        sys.exit(f"Error: --conf must be between 0 and 1, got {args.conf}.")

    # Loaded once, outside the loop: this reads the weights from disk.
    try:
        model = YOLO(args.model)
    except Exception as error:
        sys.exit(f"Error loading model '{args.model}': {error}")

    class_ids = resolve_class_ids(model, args.classes)
    watch = resolve_watch(model, args.watch)
    device = resolve_device(args.device)

    cap, description = open_source(args)

    print(f"LiveVisionAI - source: {description} | model: {args.model} | device: {device}")
    print("Keys: q quits, s saves a screenshot, + and - change the threshold.")
    if watch:
        print(f"Sentinel mode on '{watch}': events are logged to {LOG_FILE}")

    try:
        run(model, cap, args, class_ids, device, watch)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        # Always release the camera: an exclusive resource left open makes the
        # next run fail.
        cap.release()
        cv2.destroyAllWindows()
        print("Closed.")


if __name__ == "__main__":
    main()
