"""Fine-tune YOLO segmentation on Umbra radar tiles (start: model pretrained on everyday photos)."""
import os
import shutil
from pathlib import Path

from ultralytics import YOLO, settings

W = Path(__file__).resolve().parent.parent
settings.update({"sync": False, "datasets_dir": str(W / "data/training")})
if __name__ == "__main__":
    last = W / "data/training/runs/yolo/weights/last.pt"
    net = YOLO(str(last) if last.exists() else "yolo11s-seg.pt")
    def halt(trainer):  # check after every epoch, last.pt has already been written by then
        if (W / "data/training/runs/STOP").exists():
            print("stopped after epoch", trainer.epoch + 1, flush=True)
            os._exit(3)
    net.add_callback("on_model_save", halt)
    net.train(data=str(W / "data/training/tanks/yolo/data.yaml"), epochs=30, imgsz=640, batch=12, device="mps", workers=4, cache=False, resume=last.exists(),
               project=str(W / "data/training/runs"), name="yolo", exist_ok=True, single_cls=True, amp=False, patience=10, close_mosaic=6,
               hsv_h=0, hsv_s=0, hsv_v=0.35, degrees=180, flipud=0.5, fliplr=0.5, scale=0.4, overlap_mask=False, plots=False, seed=0)
    shutil.copy(W / "data/training/runs/yolo/weights/best.pt", W / "models/tanks_yolo.pt")
