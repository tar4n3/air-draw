

import argparse
import csv
import os
import random
import time

import cv2

from hand_tracker import HandTracker
from canvas import DrawCanvas
from shapes import TargetShape, TraceTrial

RESULTS_CSV = "results.csv"
CSV_FIELDS = ["timestamp", "shape", "mean_deviation_px", "max_deviation_px",
              "coverage_pct", "duration_s", "path_length_px", "n_traced_points"]


def log_result(row):
    new_file = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def random_shape(w, h):
    cx, cy = w // 2, h // 2
    r = min(w, h) // 4
    kind = random.choice(["circle", "star", "square"])
    if kind == "circle":
        return TargetShape.circle(cx, cy, r)
    if kind == "star":
        return TargetShape.star(cx, cy, r)
    return TargetShape.square(cx, cy, r * 1.6)


def main():
    parser = argparse.ArgumentParser(description="Air-drawing / whiteboard demo")
    parser.add_argument("--mode", choices=["freehand", "study"], default="freehand")
    parser.add_argument("--pen", choices=["point", "pinch"], default="point",
                         help="Gesture used to trigger drawing (default: point)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--tolerance", type=int, default=25,
                         help="Study mode: px tolerance for 'covered' target points")
    parser.add_argument("--mirror", action="store_true", default=True,
                         help="Mirror the camera feed (default: on, feels natural)")
    parser.add_argument("--eraser-radius", type=int, default=40,
                         help="Eraser size in pixels (default: 40)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}")

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not read from camera")
    h, w = frame.shape[:2]

    tracker = HandTracker(max_hands=1)
    canvas = DrawCanvas(w, h)

    trial = None
    if args.mode == "study":
        trial = TraceTrial(random_shape(w, h), tolerance_px=args.tolerance)

    pen_was_down = False
    fps_t0, fps_count, fps = time.time(), 0, 0.0

    print("Air-drawing running. Press 'q' to quit, 'c' to clear, 's' to save.")
    if args.mode == "study":
        print("Study mode: trace the orange shape. 'n' skips to a new shape.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = tracker.process(rgb)

            pen_down = False
            erasing = False
            fingertip = None
            palm_center = None

            if result.multi_hand_landmarks:
                hand_landmarks = result.multi_hand_landmarks[0]
                fingertip = tracker.fingertip_px(hand_landmarks, w, h)

                # palm check first, or an open hand also counts as pointing
                
                erasing = tracker.is_open_palm(hand_landmarks)
                if erasing:
                    palm_center = tracker.palm_center_px(hand_landmarks, w, h)
                elif args.pen == "pinch":
                    pen_down = tracker.pinch_distance(hand_landmarks) < 0.06
                else:
                    pen_down = tracker.is_pointing(hand_landmarks)

                tracker.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, tracker.mp_hands.HAND_CONNECTIONS)

            if erasing and palm_center is not None:
                canvas.erase_at(palm_center, radius=args.eraser_radius)
            elif pen_down and fingertip is not None:
                canvas.pen_down_at(fingertip)
                if trial is not None:
                    trial.add_point(fingertip)
            else:
                canvas.pen_up()

            if erasing and palm_center is not None:
                cv2.circle(frame, palm_center, args.eraser_radius,
                           (0, 0, 255), 2)
            elif fingertip is not None:
                cv2.circle(frame, fingertip, 8,
                           (0, 255, 255) if pen_down else (150, 150, 150), -1)

            display = canvas.composite_onto(frame)

            if trial is not None:
                trial.target.draw(display)
                status = f"Study: {trial.target.name} | points traced: {len(trial.traced_points)}"
                cv2.putText(display, status, (10, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


                if pen_was_down and not pen_down and len(trial.traced_points) > 30:
                    trial.finish()
                    scores = trial.score()
                    if scores:
                        scores["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
                        log_result(scores)
                        print("Trial result:", scores)
                    canvas.clear()
                    trial = TraceTrial(random_shape(w, h), tolerance_px=args.tolerance)

            pen_was_down = pen_down

            fps_count += 1
            if time.time() - fps_t0 >= 1.0:
                fps = fps_count / (time.time() - fps_t0)
                fps_count, fps_t0 = 0, time.time()
            cv2.putText(display, f"{fps:.0f} fps", (w - 100, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow("Air Draw", display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                canvas.clear()
            elif key == ord("s"):
                fname = f"airdraw_{int(time.time())}.png"
                canvas.save_png(fname, background=frame)
                print(f"Saved {fname}")
            elif key == ord("n") and trial is not None:
                canvas.clear()
                trial = TraceTrial(random_shape(w, h), tolerance_px=args.tolerance)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()