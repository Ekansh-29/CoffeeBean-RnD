"""
Train the class-agnostic "finder" model: YOLO26n, single class ("coffee_bean").

This model's only job is to draw a box around every bean -- it does not
predict color/ripeness. That's handled by the separate classifier in
src/classification/. Run src/detection/make_agnostic_dataset.py first to
generate the dataset this script trains on.
"""

from ultralytics import YOLO


def main():

    model = YOLO("yolo26n.pt")

    model.train(
        data="datasets/croppie_coffee_ug/extracted_finder/data.yaml",

        epochs=50,
        imgsz=640,
        batch=16,

        device=0,
        workers=0,

        patience=10,

        project="runs",
        name="yolo26n_finder",

        pretrained=True,
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
