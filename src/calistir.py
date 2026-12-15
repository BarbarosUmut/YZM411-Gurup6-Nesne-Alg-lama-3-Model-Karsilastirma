"""Bir modeli bir kümede çalıştırıp ham tahminleri kaydeder.
Örnek: python src/calistir.py --model yolo --agirlik yolo11n.pt --kume kontrol --out sonuclar/tahmin/yolo11n_640_kontrol.json
"""
import argparse, json, time, sys, platform, os
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from modeller import FasterRCNN, YOLO, DETR, DEVICE

def yukle(a):
    if a.model == "frcnn": return FasterRCNN(a.agirlik, nms=a.nms)
    if a.model == "yolo": return YOLO(a.agirlik, imgsz=a.imgsz)
    if a.model == "detr": return DETR(a.agirlik)
    raise ValueError(a.model)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["frcnn", "yolo", "detr"])
    ap.add_argument("--agirlik", required=True)
    ap.add_argument("--kume", required=True, choices=["gelistirme", "kontrol"])
    ap.add_argument("--goruntuler", default="goruntuler")
    ap.add_argument("--nms", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1)); torch.manual_seed(0)
    m = yukle(a)
    ids = [int(l) for l in open(f"veri/{a.kume}_ids.txt") if l.strip()]
    kayit = {"model": m.ad, "kume": a.kume, "torch": torch.__version__, "cpu": platform.processor() or platform.machine(), "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
             "thread": torch.get_num_threads(), "cihaz": DEVICE, "tahminler": {}}
    t0 = time.time()
    for k, i in enumerate(ids):
        img = Image.open(Path(a.goruntuler) / f"{i:012d}.jpg").convert("RGB")
        s = time.perf_counter(); p = m.tahmin(img); ms = (time.perf_counter() - s) * 1000
        kayit["tahminler"][str(i)] = {"boxes": p["boxes"].round(2).tolist(), "scores": p["scores"].round(5).tolist(),
                                      "labels": p["labels"].tolist(), "ms": round(ms, 1), "wh": list(img.size)}
    kayit["toplam_sn"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(kayit, open(a.out, "w"))
    print(m.ad, a.kume, len(ids), "görüntü,", kayit["toplam_sn"], "sn ->", a.out)
