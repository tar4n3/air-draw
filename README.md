# Air Draw

Draw in the air with your finger, using a webcam. No mouse, no touchscreen.

## Tech used

- **Python**
- **OpenCV** — camera feed, drawing, rendering
- **MediaPipe Hands** — hand/finger tracking
- **NumPy** — array/image math

## How it works

1. Webcam frame goes into MediaPipe, which returns hand landmarks (finger joints).
2. Index fingertip position = your cursor.
3. Gesture decides what happens:
   - **Point** (index out, other fingers curled) → draw
   - **Open palm** → erase
   - Anything else → pen up, nothing happens
4. Drawing is stored as a separate image layer, blended on top of the camera feed each frame.

Study mode adds a target shape on screen, and scores how closely you trace it (deviation, coverage, time), logging results to `results.csv`.

## Setup

```bash
python -m venv venv
venv\Scripts\activate      # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python app.py                     # freehand
python app.py --mode study        # tracing accuracy study
python app.py --pen pinch         # pinch instead of point to draw
python app.py --eraser-radius 60  # bigger eraser
python app.py --camera 1          # different camera
```

## Controls

| Key | Action |
|---|---|
| c | clear canvas |
| s | save PNG |
| n | (study mode) new shape |
| q / Esc | quit |

## Notes

- Needs a working webcam.
- No GPU needed, runs on CPU.
- If gestures feel off, tweak the thresholds in `hand_tracker.py` (`is_pointing`, `is_open_palm`).