from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_DIR = Path("datasets/croppie_coffee_ug/extracted")

CLASS_NAMES = {
    0: "dark_brown",
    1: "green",
    2: "low_visibility",
    3: "red",
    4: "yellow",
}

# Colors are in RGB format for matplotlib
CLASS_COLORS = {
    0: (120, 70, 30),     # dark brown
    1: (0, 180, 0),       # green
    2: (80, 80, 255),     # blue
    3: (220, 0, 0),       # red
    4: (230, 180, 0),     # yellow
}


# --------------------------------------------------
# Draw annotations
# --------------------------------------------------

def draw_annotations(image_path, label_path):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    with open(label_path, "r") as file:
        lines = file.readlines()

    for line in lines:

        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id, x, y, w, h = map(float, parts)
        class_id = int(class_id)

        # YOLO normalized coordinates → pixel coordinates

        x1 = int((x - w / 2) * width)
        y1 = int((y - h / 2) * height)
        x2 = int((x + w / 2) * width)
        y2 = int((y + h / 2) * height)

        color = CLASS_COLORS[class_id]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            image,
            CLASS_NAMES[class_id],
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    return image


# --------------------------------------------------
# Display random samples
# --------------------------------------------------

def show_samples(split="train", number_of_samples=6):

    images_dir = DATASET_DIR / split / "images"
    labels_dir = DATASET_DIR / split / "labels"

    image_files = list(images_dir.glob("*.jpg"))

    samples = random.sample(
        image_files,
        min(number_of_samples, len(image_files))
    )

    for image_path in samples:

        label_path = labels_dir / f"{image_path.stem}.txt"

        image = draw_annotations(
            image_path,
            label_path
        )

        plt.figure(figsize=(10, 7))

        plt.imshow(image)

        plt.title(image_path.name)

        plt.axis("off")

        plt.show()


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    show_samples(
        split="train",
        number_of_samples=6
    )