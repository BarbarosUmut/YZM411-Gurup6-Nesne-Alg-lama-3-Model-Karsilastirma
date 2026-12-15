"""Adım 5: Aynı donanımda görüntü başına ms. 10 geliştirme görüntüsüyle ısınma, sonra kontrol kümesinin
ilk 50 görüntüsünde ölçüm; medyan raporlanır. Ölçülen süre: kodu çözülmüş PIL görüntü -> kutu listesi
(ön işleme + ileri geçiş + son işleme/NMS). Diskten okuma dahil değil. Modeller sırayla, tek başına çalıştırılır.
Kullanım: python src/hiz.py --frcnn <pth> --detr <klasör> --yolo yolo11n.pt [--ek-yolo ...]
"""
import argparse, json, platform, time, sys, os
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from modeller import FasterRCNN, YOLO, DETR, DEVICE

def olc(m, gel, kon, G):
    for i in gel[:10]: m.tahmin(Image.open(G / f"{i:012d}.jpg").convert("RGB"))
    t = []
    for i in kon[:50]:
        img = Image.open(G / f"{i:012d}.jpg").convert("RGB"); img.load()
        s = time.perf_counter(); m.tahmin(img)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t.append((time.perf_counter() - s) * 1000)
    return {"model": m.ad, "medyan_ms": float(np.median(t)), "p25": float(np.percentile(t, 25)), "p75": float(np.percentile(t, 75)), "n": len(t)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frcnn"); ap.add_argument("--detr"); ap.add_argument("--yolo", nargs="*", default=[])
    ap.add_argument("--yolo-imgsz", nargs="*", type=int, default=[640]); ap.add_argument("--goruntuler", default="goruntuler")
    ap.add_argument("--out", default="sonuclar/hiz.json"); a = ap.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    gel = [int(l) for l in open("veri/gelistirme_ids.txt")]; kon = [int(l) for l in open("veri/kontrol_ids.txt")]; G = Path(a.goruntuler)
    donanim = {"cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].split(":", 1)[1].strip() if os.path.exists("/proc/cpuinfo") else platform.processor(),
               "cekirdek": os.cpu_count(), "torch_thread": torch.get_num_threads(), "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else False, "torch": torch.__version__, "cihaz": DEVICE}
    res = []
    if a.frcnn: res.append(olc(FasterRCNN(a.frcnn), gel, kon, G))
    if a.detr: res.append(olc(DETR(a.detr), gel, kon, G))
    for y in a.yolo:
        for s in a.yolo_imgsz: res.append(olc(YOLO(y, imgsz=s), gel, kon, G))
    json.dump({"donanim": donanim, "sonuc": res}, open(a.out, "w"), indent=1)
    print(json.dumps(donanim)); [print(r) for r in res]
