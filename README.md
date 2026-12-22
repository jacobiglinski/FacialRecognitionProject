# Real-Time Facial Recognition

A Python app that recognizes known people in a live webcam feed and labels each face with a name and bounding box. Face recognition runs in a separate process, so the video stays smooth while the slower identification happens in the background.

<!-- Add a screenshot or GIF of the app running here, e.g.:
![Demo](docs/demo.gif)
-->

## Features

- Identifies known faces from a folder of reference photos
- Draws a box and name label on each recognized face in real time
- Keeps the video smooth by running recognition in a separate worker process
- Retries at half size when no face is found in a reference photo

## How it works

Finding *where* a face is in a frame is fast. Working out *who* it is (computing a 128-dimension face encoding and comparing it to the known faces) takes about 0.5 s per frame. Doing both in the video loop made the video stutter, so the work is split between two processes:

```
 Main process (every frame)                 Worker process (as fast as it can)
 ─────────────────────────                  ──────────────────────────────────
 read webcam frame
 shrink to 1/4 size
 detect face locations ──── frame ────────▶ detect + encode faces
                            (queue, size 1) compare against known encodings
 match each face to the  ◀── names + boxes ─ send back (name, location) pairs
 closest named result
 draw boxes and labels
```

- **Frame queue (size 1):** the main loop only hands over a frame when the worker is ready for one, so it never blocks and frames never pile up.
- **Matching names to faces:** the worker's answer is a few frames old, so each face detected in the current frame takes the name of the closest recognized face, as long as it is within about one face-width. The label follows your face as you move.

## Project structure

| File | Purpose |
|---|---|
| `webcam_recognition.py` | Main app: live webcam recognition |
| `basics.py` | First experiment: detects and compares faces in two still images |
| `ImagesBasic/` | Reference photos of known people. The file name is used as the person's name |
| `requirements.txt` | Dependencies |

## Setup

Tested with Python 3.12 on Windows. The setup uses a prebuilt `dlib` package, so you don't need Visual Studio or CMake.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install face_recognition --no-deps
```

## Usage

1. Add a clear, front-facing photo of each person to `ImagesBasic/`, named after them (for example `jane.jpg` shows up as **JANE**).
2. From the project folder, run:

   ```bash
   python webcam_recognition.py
   ```

3. Press **q** in the video window to quit.

## Built with

- [OpenCV](https://opencv.org/): webcam capture, image processing and drawing
- [face_recognition](https://github.com/ageitgey/face_recognition) / [dlib](http://dlib.net/): face detection and encodings
- Python `multiprocessing`: runs recognition alongside the video loop
