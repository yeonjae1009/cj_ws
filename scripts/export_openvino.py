from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parents[1]
PT_MODEL = BASE_DIR / "models" / "yolo26n-pose.pt"

def main():
    model = YOLO(str(PT_MODEL))

    model.export(
        format="openvino",
        imgsz=640,
        half=False
    )

    print("OpenVINO export finished.")

if __name__ == "__main__":
    main()