from ultralytics import YOLO

# load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# train using built-in dataset
model.train(
    data="coco128.yaml",
    epochs=10,
    imgsz=640
)