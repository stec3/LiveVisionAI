# LiveVisionAI

*[Leggi in italiano](README.it.md)*

Real-time object detection from your webcam, powered by YOLO. Point your camera at anything and watch it get labeled instantly: "person 99%", "cup 94%", "cell phone 89%".

> 🚧 Demo GIF coming soon.

## What it does

LiveVisionAI turns on your webcam and detects 80 types of everyday objects (people, animals, vehicles, common items) in real time, drawing colored bounding boxes with label and confidence score.

- **Live counter** — how many of each object are on screen right now
- **Screenshots** — press `s` to save the annotated frame to `captures/`
- **Adjustable threshold** — press `+` / `-` to change the confidence cutoff without restarting
- **Sentinel mode** — pick an object to watch: when it shows up you get a beep, an on-screen alert, a timestamped screenshot and a line in a log file
- **Class filter** — show only the categories you care about
- **Object tracking** — follow the same object across frames with a persistent ID
- **Video files** — run detection on a recorded video instead of the webcam

## Why it's cool

- Runs on a regular laptop, no special GPU required
- Live demo: point the camera at anything, watch it get recognized
- Showcases computer vision, applied AI models, and real-time video processing

## How it works

Object detection is powered by **YOLO** (`ultralytics` library), a pre-trained open-source computer vision model. Each frame from the camera is passed to the model, which returns the objects it found with their coordinates and confidence; the app draws them on the frame and shows the result. Everything runs locally — free, no API key required.

On Apple Silicon the model runs on the GPU through PyTorch's MPS backend, detected automatically.

## Tech stack

- Python 3.10+
- [ultralytics](https://github.com/ultralytics/ultralytics) (YOLO)
- OpenCV (webcam capture and video rendering)

## Installation

```bash
git clone https://github.com/stec3/LiveVisionAI.git
cd LiveVisionAI
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The model weights (~6 MB for `yolov8n.pt`) are downloaded automatically on first run.

## Usage

```bash
python main.py
```

### Options

| Option | What it does |
|---|---|
| `--webcam N` | which camera to use (default: `0`) |
| `--video FILE` | run on a video file instead of the webcam |
| `--model NAME` | YOLO model to load (default: `yolov8n.pt`; try `yolov8s.pt` for more accuracy) |
| `--conf X` | starting confidence threshold, 0 to 1 (default: `0.5`) |
| `--classes "a,b"` | show only these classes, comma separated |
| `--watch NAME` | sentinel mode on the given object |
| `--track` | assign a persistent ID to each object across frames |
| `--device D` | `auto`, `cpu`, `mps` or `cuda` (default: `auto`) |

### Keys

| Key | Action |
|---|---|
| `q` / `Esc` | quit |
| `s` | save an annotated screenshot |
| `+` / `-` | raise or lower the confidence threshold |

### Examples

```bash
# Watch for people and log every appearance
python main.py --watch person

# Only people and dogs, higher confidence
python main.py --classes "person,dog" --conf 0.6

# Detection with tracking IDs on a recorded video
python main.py --video clip.mp4 --track
```

Sentinel events are appended to `sentinel_log.txt`:

```
2026-08-03 15:38:01 | person detected (x3) | captures/sentinel_person_20260803_153801_009.jpg
```

## Roadmap

- [ ] Web interface with Streamlit
- [ ] Telegram notification when sentinel mode triggers
- [ ] People-crossing-a-line counter (retail style)
- [ ] Training on custom object classes

## License

MIT
