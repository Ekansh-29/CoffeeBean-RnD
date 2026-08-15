from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model("bus.jpg", save=True)

result = results[0]

print("Classes:")
print(result.names)

print("\nDetected objects:")

for box in result.boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])
    coordinates = box.xyxy[0].tolist()

    print(
        f"Class: {result.names[class_id]} | "
        f"Confidence: {confidence:.2f} | "
        f"Box: {coordinates}"
    )