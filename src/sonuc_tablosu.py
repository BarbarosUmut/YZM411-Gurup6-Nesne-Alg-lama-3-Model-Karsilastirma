"""Ortak kural 7 biçiminde sonuç tablosu: Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not"""
import json
from pathlib import Path
import pandas as pd
R = json.load(open("sonuclar/rapor.json")); E = R["esikler"]
H = json.load(open("sonuclar/hiz.json")) if Path("sonuclar/hiz.json").exists() else {"sonuc": []}
ms = {h["model"]: h["medyan_ms"] for h in H["sonuc"]}
f = lambda x: f"{x:.3f}".replace(".", ",")
gel = {m: pd.read_csv(f"sonuclar/esik_tarama_gelistirme_{ad}.csv") for m, ad in
       {"Faster R-CNN": "frcnn_nms0.5", "YOLO11n": "yolo11n_640", "DETR": "detr"}.items()}
satir = []
def ek(*a): satir.append(dict(zip(["Adım", "Yöntem ve ayar", "Ölçüt", "Tahmin", "Geliştirme", "Kontrol", "Not"], a)))
mad = {"Faster R-CNN": "Faster R-CNN R50-FPN (torchvision COCO_V1), NMS 0,5", "YOLO11n": "YOLO11n (Ultralytics), imgsz 640, NMS 0,7", "DETR": "DETR R50 (facebook/detr-resnet-50)"}
for m, a in R["ana"].items():
    g = gel[m].loc[gel[m].F1.idxmax()]
    ek("3 (H1)", f"{mad[m]}; skor eşiği {str(E[m]).replace('.', ',')}", "Precision / Recall (IoU 0,5)", "P/R person > car > bicycle",
       f"eşik seçimi: F1 {f(g.F1)}", f"{f(a['P'])} / {f(a['R'])}", f"TP {a['TP']}, FP {a['FP']}, FN {a['FN']}")
for p in R["pycoco"]:
    ek("4 (H3)", f"{p['model']}; eşiksiz", "mAP@0,5 kendi / pycocotools", "Kendi ile pycocotools farkı < 0,01", "—",
       f"{f(p['AP50_kendi'])} / {f(p['AP50_pycocotools'])}", f"fark {p['fark']:+.4f}".replace(".", ","))
for m, v in ms.items():
    if m.startswith("yolo") and m != "yolo11n (imgsz=640)": continue  # diğer YOLO hızları D3/D4 satırlarında
    ek("5 (H3)", m, "ms / görüntü (medyan, 50 görüntü)", "YOLO11n ≥ 10× hızlı", "—", f"{v:.1f}".replace(".", ","), "CPU, 4 çekirdek")
b = pd.DataFrame(R["boyut"])
for m in R["ana"]:
    r = b[b.model == m].set_index("boyut").recall
    ek("6 (H4)", f"{m}; donmuş eşik", "Recall küçük / orta / büyük", "Küçükte < 0,5; büyükte > 0,9", "—",
       " / ".join(f(x) for x in r.values), "")
o = pd.DataFrame(R["ortme"])
for m in R["ana"]:
    r = o[o.model == m].set_index("grup").recall
    ek("H4", f"{m}; örtme vekili ≥ %30", "Recall örtülü / örtülmemiş", "Örtülüde ≥ 10 puan düşük", "—",
       f"{f(r['örtülü (≥%30)'])} / {f(r['örtülmemiş'])}", "")
for d in R["D1"]:
    ek("D1", f"{d['model']}; skor eşiği {str(d['skor_esik']).replace('.', ',')}", "Precision / Recall", "0,3→0,7: R ↓ > 15 puan", "—", f"{f(d['P'])} / {f(d['R'])}", f"FP {d['FP']}, FN {d['FN']}")
for d in R["D2"]:
    ek("D2", f"{d['model']}; eşleme IoU {str(d['iou_esik']).replace('.', ',')}", "mAP (3 sınıf)", "IoU 0,7'de ≥ 15 puan düşüş", "—", f(d["mAP"]), "")
for d in R["D3"]:
    ek("D3", f"YOLO11n imgsz {d['imgsz']}", "mAP@0,5 / küçük recall", "1280'de küçük recall +10 puan", "—", f"{f(d['mAP50'])} / {f(d['R_kucuk'])}",
       f"{ms.get(f'yolo11n (imgsz={d['imgsz']})', float('nan')):.1f} ms".replace(".", ","))
for d in R["D4"]:
    ek("D4", f"YOLO11{d['boyut']} imgsz 640", "mAP@0,5", "n→m +8–12 puan", "—", f(d["mAP50"]),
       f"{ms.get(f'yolo11{d['boyut']} (imgsz=640)', float('nan')):.1f} ms".replace(".", ","))
for d in R["D5"]:
    ek("D5", f"Faster R-CNN box_nms_thresh {str(d['nms']).replace('.', ',')}", "FP / Recall / örtülü recall", "0,7'de FP ↑, örtülü R ↑", "—",
       f"{d['FP']} / {f(d['R'])} / {f(d['R_ortulu'])}", "")
# Hata incelemesinin sonraki kontrolleri (ortak kural 6: ayrı satır)
d3 = {d["imgsz"]: d for d in R["D3"]}; d5 = {d["nms"]: d for d in R["D5"]}
if 640 in d3 and 1280 in d3:
    ek("Hata 1 kontrol", "YOLO11n imgsz 640 → 1280 (küçük nesne kaçırma)", "Küçük nesne recall", "Artacak", "—",
       f"{f(d3[640]['R_kucuk'])} → {f(d3[1280]['R_kucuk'])}", f"FP {d3[640]['FP']} → {d3[1280]['FP']}")
if 0.5 in d5 and 0.7 in d5:
    ek("Hata 2 kontrol", "Faster R-CNN NMS 0,5 → 0,7 (örtülü nesne kaçırma)", "Örtülü recall", "Artacak", "—",
       f"{f(d5[0.5]['R_ortulu'])} → {f(d5[0.7]['R_ortulu'])}", f"FP {d5[0.5]['FP']} → {d5[0.7]['FP']}")
df = pd.DataFrame(satir); df.to_csv("sonuclar/sonuc_tablosu.csv", index=False)
open("sonuclar/sonuc_tablosu.md", "w").write(df.to_markdown(index=False))
print(len(df), "satır")

# Hata örneklerinin kendi görüntüsünde sonraki kontrol (aynı donmuş eşik)
import sys; sys.path.insert(0, "src")
from analiz import gt_yukle, tahmin_yukle, ozet, SINIF as _S
from olcum import degerlendir
Gk = gt_yukle("kontrol"); sec = json.load(open("sonuclar/hata_ornekleri/secim.json"))
def tek(ad, t, i):
    _, p = tahmin_yukle(f"{ad}_kontrol"); o = ozet(degerlendir({i: p[i]}, {i: Gk[i]}, _S, 0.5, t)[0])
    return f"{o['TP']}/{o['TP'] + o['FN']} bulundu, FP {o['FP']}"
i1, i2 = sec[0]["img_id"], sec[1]["img_id"]
ek("Hata 1 kontrol (görüntü)", f"YOLO11n imgsz 640 → 1280, {i1:012d}.jpg", "TP/GT, FP", "Artacak", "—",
   f"{tek('yolo11n_640', E['YOLO11n'], i1)} → {tek('yolo11n_1280', E['YOLO11n'], i1)}", "")
ek("Hata 2 kontrol (görüntü)", f"Faster R-CNN NMS 0,5 → 0,7, {i2:012d}.jpg", "TP/GT, FP", "Artacak", "—",
   f"{tek('frcnn_nms0.5', E['Faster R-CNN'], i2)} → {tek('frcnn_nms0.7', E['Faster R-CNN'], i2)}", "")
df = pd.DataFrame(satir); df.to_csv("sonuclar/sonuc_tablosu.csv", index=False)
open("sonuclar/sonuc_tablosu.md", "w").write(df.to_markdown(index=False))
print(len(df), "satır (hata kontrolleri dahil)")
