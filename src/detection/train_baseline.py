from ultralytics import YOLO


def main():

    model = YOLO("yolo11n.pt")

    model.train(
        data="datasets/croppie_coffee_ug/extracted/data.yaml",

        epochs=50,
        imgsz=640,
        batch=16,

        device=0,
        workers=0,

        patience=10,

        project="runs",
        name="yolo11n_baseline",

        pretrained=True,
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    main()