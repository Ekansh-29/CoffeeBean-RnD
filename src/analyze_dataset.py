from pathlib import Path
from collections import Counter


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_DIR = Path("datasets/croppie_coffee_ug/extracted")

CLASS_NAMES = {
    0: "dark_brown_cherry",
    1: "green_cherry",
    2: "low_visibility_unsure",
    3: "red_cherry",
    4: "yellow_cherry",
}


# --------------------------------------------------
# Analyze one dataset split
# --------------------------------------------------

def analyze_split(split_name):
    split_dir = DATASET_DIR / split_name
    labels_dir = split_dir / "labels"
    images_dir = split_dir / "images"

    label_files = list(labels_dir.glob("*.txt"))
    image_files = list(images_dir.glob("*"))

    class_counts = Counter()
    images_per_class = Counter()
    total_boxes = 0

    for label_file in label_files:

        classes_in_image = set()

        with open(label_file, "r") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                class_id = int(parts[0])

                class_counts[class_id] += 1
                total_boxes += 1

                classes_in_image.add(class_id)

        for class_id in classes_in_image:
            images_per_class[class_id] += 1

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} DATASET")
    print("=" * 60)

    print(f"Images:           {len(image_files)}")
    print(f"Label files:      {len(label_files)}")
    print(f"Bounding boxes:   {total_boxes}")

    print("\nBounding boxes per class:")
    print("-" * 60)

    for class_id, class_name in CLASS_NAMES.items():
        count = class_counts[class_id]

        percentage = (
            count / total_boxes * 100
            if total_boxes > 0
            else 0
        )

        print(
            f"{class_id}: {class_name:<25} "
            f"{count:>7} "
            f"({percentage:>6.2f}%)"
        )

    print("\nImages containing each class:")
    print("-" * 60)

    for class_id, class_name in CLASS_NAMES.items():
        print(
            f"{class_id}: {class_name:<25} "
            f"{images_per_class[class_id]:>7}"
        )


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    analyze_split("train")
    analyze_split("val")