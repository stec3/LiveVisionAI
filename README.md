# LiveVisionAI

*[Leggi in italiano](README.it.md)*

Real-time object detection from your webcam, powered by YOLO. Point your camera at anything and watch it get labeled instantly: "person 99%", "cup 94%", "cell phone 89%".

> 🚧 Work in progress — demo GIF coming soon.

## What it does

LiveVisionAI turns on your webcam and detects 80 types of everyday objects (people, animals, vehicles, common items) in real time, drawing colored bounding boxes with label and confidence score.

Extra features:
- Live object counter on screen
- Screenshot capture
- "Sentinel mode": get alerted (sound + logged screenshot) when a chosen object appears, e.g. a person

## Why it's cool

- Runs on a regular laptop, no special GPU required
- Live demo: point the camera at anything, watch it get recognized
- Showcases computer vision, applied AI models, and real-time video processing

## How it works

Object detection is powered by **YOLO** (`ultralytics` library), a pre-trained open-source computer vision model. Everything runs locally — free, no API key required.

## Tech stack

- Python 3.12
- [ultralytics](https://github.com/ultralytics/ultralytics) (YOLO)
- OpenCV (webcam capture and video rendering)

## Installation

```bash
git clone https://github.com/<your-username>/LiveVisionAI.git
cd LiveVisionAI
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

More options (webcam selection, model size, sentinel mode) coming soon.

## Roadmap

- [ ] Web interface with Streamlit
- [ ] Telegram notification when sentinel mode triggers
- [ ] People-crossing-a-line counter (retail style)
- [ ] Training on custom object classes

## License

MIT
