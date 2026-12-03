"""YOLO-Segmentierung auf Umbra-Radarkacheln nachtrainieren (Start: auf Alltagsfotos vortrainiertes Modell)."""
import os
import shutil
from pathlib import Path

from ultralytics import YOLO, settings

W = Path(__file__).resolve().parent.parent
settings.update({"sync": False, "datasets_dir": str(W / "daten/training")})
if __name__ == "__main__":
    letzter = W / "daten/training/laeufe/yolo/weights/last.pt"
    netz = YOLO(str(letzter) if letzter.exists() else "yolo11s-seg.pt")
    def anhalten(trainer):  # nach jeder Runde prüfen, last.pt ist dann schon geschrieben
        if (W / "daten/training/laeufe/STOPP").exists():
            print("angehalten nach Runde", trainer.epoch + 1, flush=True)
            os._exit(3)
    netz.add_callback("on_model_save", anhalten)
    netz.train(data=str(W / "daten/training/tanks/yolo/daten.yaml"), epochs=30, imgsz=640, batch=12, device="mps", workers=4, cache=False, resume=letzter.exists(),
               project=str(W / "daten/training/laeufe"), name="yolo", exist_ok=True, single_cls=True, amp=False, patience=10, close_mosaic=6,
               hsv_h=0, hsv_s=0, hsv_v=0.35, degrees=180, flipud=0.5, fliplr=0.5, scale=0.4, overlap_mask=False, plots=False, seed=0)
    shutil.copy(W / "daten/training/laeufe/yolo/weights/best.pt", W / "modelle/tanks_yolo.pt")
