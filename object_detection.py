"""
Real-Time Object Detection using YOLOv8 and Python
Author: Buddineni Rakshith
GitHub: https://github.com/your-username/object-detection-yolov8
License: MIT
"""

import cv2
import numpy as np
import argparse
import os
import time
from ultralytics import YOLO


# ──────────────────────────────────────────────
#  Configuration
# ──────────────────────────────────────────────
MODEL_PATH   = "yolov8n.pt"   # yolov8n / yolov8s / yolov8m / yolov8l / yolov8x
CONFIDENCE   = 0.5            # Minimum confidence threshold
IOU_THRESH   = 0.45           # NMS IoU threshold
OUTPUT_DIR   = "output"       # Folder to save results

# Colour palette — one colour per class (BGR)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8)


# ──────────────────────────────────────────────
#  Helper: Draw Detections
# ──────────────────────────────────────────────
def draw_detections(frame: np.ndarray, results, class_names: list) -> np.ndarray:
    """Draw bounding boxes and labels on a frame."""
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            label = class_names[cls] if cls < len(class_names) else str(cls)

            color = [int(c) for c in COLORS[cls % 100]]

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            text       = f"{label}  {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)

            # Label text
            cv2.putText(
                frame, text,
                (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2
            )

    return frame


# ──────────────────────────────────────────────
#  Mode 1: Image Detection
# ──────────────────────────────────────────────
def detect_image(model: YOLO, image_path: str) -> None:
    """Run detection on a single image and save the result."""
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    print(f"[INFO] Running detection on image: {image_path}")
    results = model(frame, conf=CONFIDENCE, iou=IOU_THRESH, verbose=False)
    output  = draw_detections(frame, results, model.names)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename   = os.path.basename(image_path)
    save_path  = os.path.join(OUTPUT_DIR, f"detected_{filename}")
    cv2.imwrite(save_path, output)
    print(f"[INFO] Result saved → {save_path}")

    cv2.imshow("YOLOv8 — Image Detection", output)
    print("[INFO] Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
#  Mode 2: Video Detection
# ──────────────────────────────────────────────
def detect_video(model: YOLO, video_path: str) -> None:
    """Run detection on a video file and save the result."""
    if not os.path.exists(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename  = os.path.basename(video_path)
    save_path = os.path.join(OUTPUT_DIR, f"detected_{filename}")
    writer    = cv2.VideoWriter(
        save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (width, height)
    )

    print(f"[INFO] Processing video: {video_path}")
    frame_count = 0
    start_time  = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=CONFIDENCE, iou=IOU_THRESH, verbose=False)
        output  = draw_detections(frame, results, model.names)

        # FPS overlay
        elapsed   = time.time() - start_time
        frame_count += 1
        fps_text  = f"FPS: {frame_count / elapsed:.1f}"
        cv2.putText(output, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        writer.write(output)
        cv2.imshow("YOLOv8 — Video Detection (Q to quit)", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit by user.")
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Result saved → {save_path}")


# ──────────────────────────────────────────────
#  Mode 3: Webcam (Live) Detection
# ──────────────────────────────────────────────
def detect_webcam(model: YOLO, cam_index: int = 0) -> None:
    """Run real-time detection from a webcam stream."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Could not open webcam (index {cam_index}).")
        return

    print(f"[INFO] Starting live webcam detection. Press Q to quit.")
    frame_count = 0
    start_time  = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Empty frame — skipping.")
            continue

        results = model(frame, conf=CONFIDENCE, iou=IOU_THRESH, verbose=False)
        output  = draw_detections(frame, results, model.names)

        # FPS overlay
        elapsed     = time.time() - start_time
        frame_count += 1
        fps_text    = f"FPS: {frame_count / elapsed:.1f}"
        cv2.putText(output, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Object count overlay
        total_objects = sum(len(r.boxes) for r in results)
        cv2.putText(output, f"Objects: {total_objects}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)

        cv2.imshow("YOLOv8 — Live Detection (Q to quit)", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit by user.")
            break

    cap.release()
    cv2.destroyAllWindows()


# ──────────────────────────────────────────────
#  CLI Entry Point
# ──────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection with YOLOv8"
    )
    parser.add_argument(
        "--mode", type=str, default="webcam",
        choices=["image", "video", "webcam"],
        help="Detection mode: image | video | webcam  (default: webcam)"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Path to image or video file (required for image/video modes)"
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_PATH,
        help=f"YOLOv8 model weights  (default: {MODEL_PATH})"
    )
    parser.add_argument(
        "--conf", type=float, default=CONFIDENCE,
        help=f"Confidence threshold  (default: {CONFIDENCE})"
    )
    parser.add_argument(
        "--iou", type=float, default=IOU_THRESH,
        help=f"NMS IoU threshold  (default: {IOU_THRESH})"
    )
    parser.add_argument(
        "--cam", type=int, default=0,
        help="Webcam device index  (default: 0)"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Override globals from CLI
    global CONFIDENCE, IOU_THRESH
    CONFIDENCE = args.conf
    IOU_THRESH = args.iou

    print(f"[INFO] Loading model: {args.model}")
    model = YOLO(args.model)
    print(f"[INFO] Model loaded  |  Classes: {len(model.names)}")

    if args.mode == "image":
        if not args.source:
            print("[ERROR] Please provide --source <image_path> for image mode.")
            return
        detect_image(model, args.source)

    elif args.mode == "video":
        if not args.source:
            print("[ERROR] Please provide --source <video_path> for video mode.")
            return
        detect_video(model, args.source)

    else:  # webcam
        detect_webcam(model, args.cam)


if __name__ == "__main__":
    main()
