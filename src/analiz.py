"""Tahmin dosyalarından bütün ölçümleri üretir (H1-H4, D1-D5, pycocotools karşılaştırması).
Kullanım: python src/analiz.py   (sonuclar/tahmin/*.json okunur, sonuclar/ altına tablo ve grafik yazılır)
"""
import json, sys, copy
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from olcum import degerlendir, iou

SINIF = {1: "person", 2: "bicycle", 3: "car"}
KUCUK, ORTA = 32 ** 2, 96 ** 2
ORTME_ESIK = 0.30   # gerçek kutunun >= %30'u başka gerçek kutularca örtülüyorsa "örtülü" sayılır (vekil ölçü)
T = Path("sonuclar/tahmin"); OUT = Path("sonuclar")

def gt_yukle(kume):
    d = json.load(open(f"veri/gt_{kume}.json"))
    g = {im["id"]: {"boxes": [], "labels": []} for im in d["images"]}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        g[a["image_id"]]["boxes"].append([x, y, x + w, y + h]); g[a["image_id"]]["labels"].append(a["category_id"])
    for v in g.values():
        b = np.array(v["boxes"], float).reshape(-1, 4); v["boxes"] = b; v["labels"] = np.array(v["labels"], int)
        v["areas"] = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])     # kutu alanı (ödevdeki tanım)
        v["ortme"] = ortme_orani(b)
    return g

def ortme_orani(b):
    """Her kutunun, görüntüdeki diğer gerçek kutularla kesişen alanının kendi alanına oranı (en büyük tek örtüşme)."""
    n = len(b); r = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i == j: continue
            w = max(0, min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])); h = max(0, min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]))
            a = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
            r[i] = max(r[i], w * h / max(a, 1e-9))
    return r

def tahmin_yukle(ad):
    d = json.load(open(T / f"{ad}.json"))
    p = {int(k): {"boxes": np.array(v["boxes"], float).reshape(-1, 4), "scores": np.array(v["scores"], float),
                  "labels": np.array(v["labels"], int), "ms": v["ms"]} for k, v in d["tahminler"].items()}
    return d, p

def ozet(sonuc):
    TP = sum(s["TP"] for s in sonuc.values()); FP = sum(s["FP"] for s in sonuc.values()); FN = sum(s["FN"] for s in sonuc.values())
    P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
    return {"TP": TP, "FP": FP, "FN": FN, "P": P, "R": R, "F1": 2 * P * R / max(P + R, 1e-12),
            "mAP50": float(np.nanmean([s["AP"] for s in sonuc.values()]))}

def esik_sec(p, g):
    """Geliştirme kümesinde 0.05..0.95 eşikleri tarar, üç sınıf birleşik F1'i en büyük olanı seçer."""
    satir = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        s, _ = degerlendir(p, g, SINIF, 0.5, t); o = ozet(s); satir.append({"esik": t, **{k: o[k] for k in ["P", "R", "F1"]}})
    df = pd.DataFrame(satir); return float(df.loc[df.F1.idxmax(), "esik"]), df

def boyut_recall(kayit):
    df = pd.DataFrame(kayit)
    df["boyut"] = pd.cut(df.alan, [0, KUCUK, ORTA, np.inf], labels=["küçük (<32²)", "orta (32²–96²)", "büyük (>96²)"], right=False)
    return df

def pycoco_ap50(p, kume):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(f"veri/gt_{kume}.json")
        dets = [{"image_id": i, "category_id": int(l), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)}
                for i, v in p.items() for b, s, l in zip(v["boxes"], v["scores"], v["labels"])]
        dt = gt.loadRes(dets); E = COCOeval(gt, dt, "bbox"); E.params.catIds = [1, 2, 3]
        E.evaluate(); E.accumulate(); E.summarize()
    pr = E.eval["precision"][0, :, :, 0, 2]   # IoU=0.50, tüm alanlar, maxDets=100
    per = {SINIF[c]: float(np.mean(pr[:, k][pr[:, k] > -1])) for k, c in enumerate(E.params.catIds)}
    return float(E.stats[1]), per

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    G = {k: gt_yukle(k) for k in ["gelistirme", "kontrol"]}
    ANA = {"Faster R-CNN": "frcnn_nms0.5", "YOLO11n": "yolo11n_640", "DETR": "detr"}
    rapor = {"esikler": {}, "ana": {}, "sinif": [], "boyut": [], "ortme": [], "pycoco": [], "D1": [], "D2": [], "D3": [], "D4": [], "D5": []}
    esik_df = {}
    # --- Adım 3: eşik geliştirmede seçilir ve dondurulur
    for m, ad in ANA.items():
        _, p = tahmin_yukle(f"{ad}_gelistirme")
        t, df = esik_sec(p, G["gelistirme"]); rapor["esikler"][m] = t; esik_df[m] = df
        df.to_csv(OUT / f"esik_tarama_gelistirme_{ad}.csv", index=False)
    json.dump(rapor["esikler"], open(OUT / "donmus_esikler.json", "w"), indent=1)
    # --- Kontrol kümesinde rapor
    gk = G["kontrol"]; kontrol_kayit = {}
    for m, ad in ANA.items():
        meta, p = tahmin_yukle(f"{ad}_kontrol"); t = rapor["esikler"][m]
        s_ap, _ = degerlendir(p, gk, SINIF, 0.5, None)              # eşiksiz -> AP
        s_t, kay = degerlendir(p, gk, SINIF, 0.5, t)                # donmuş eşik -> TP/FP/FN, P/R, boyut
        o = ozet(s_t); o["mAP50"] = ozet(s_ap)["mAP50"]; o["esik"] = t
        rapor["ana"][m] = o
        for c in SINIF:
            rapor["sinif"].append({"model": m, "sinif": SINIF[c], "n_gt": s_t[c]["n_gt"], "TP": s_t[c]["TP"], "FP": s_t[c]["FP"],
                                   "FN": s_t[c]["FN"], "P": s_t[c]["precision"], "R": s_t[c]["recall"], "AP50_kendi": s_ap[c]["AP"]})
        df = boyut_recall(kay); df["model"] = m; kontrol_kayit[m] = df
        for b, gg in df.groupby("boyut", observed=True):
            rapor["boyut"].append({"model": m, "boyut": b, "n": len(gg), "recall": gg.bulundu.mean()})
        for o_ad, gg in df.groupby(df.ortme >= ORTME_ESIK):
            rapor["ortme"].append({"model": m, "grup": "örtülü (≥%30)" if o_ad else "örtülmemiş", "n": len(gg), "recall": gg.bulundu.mean()})
        pc, pcs = pycoco_ap50(p, "kontrol")
        rapor["pycoco"].append({"model": m, "AP50_kendi": o["mAP50"], "AP50_pycocotools": pc, "fark": o["mAP50"] - pc,
                                **{f"{k}_kendi": s_ap[c]["AP"] for c, k in SINIF.items()}, **{f"{k}_pycoco": v for k, v in pcs.items()}})
        # D1: skor eşiği 0.3 / 0.5 / 0.7 ; D2: IoU 0.3 / 0.5 / 0.7
        for t2 in [0.3, 0.5, 0.7]:
            o2 = ozet(degerlendir(p, gk, SINIF, 0.5, t2)[0]); rapor["D1"].append({"model": m, "skor_esik": t2, "P": o2["P"], "R": o2["R"], "FP": o2["FP"], "FN": o2["FN"]})
            s3, _ = degerlendir(p, gk, SINIF, t2, None)
            rapor["D2"].append({"model": m, "iou_esik": t2, "mAP": ozet(s3)["mAP50"], **{f"AP_{SINIF[c]}": s3[c]["AP"] for c in SINIF}})
        # H2 eğrisi (kontrolde yalnız gösterim; seçim geliştirmede yapıldı)
        egri = []
        for t2 in np.round(np.arange(0.05, 0.96, 0.05), 2):
            o2 = ozet(degerlendir(p, gk, SINIF, 0.5, t2)[0]); egri.append({"esik": t2, "P": o2["P"], "R": o2["R"]})
        pd.DataFrame(egri).to_csv(OUT / f"esik_egrisi_kontrol_{ad}.csv", index=False)
        # PR eğrisi (person)
        np.save(OUT / f"pr_{ad}.npy", np.array([s_ap[1]["_tp"], s_ap[1]["_skor"]], dtype=object), allow_pickle=True)
    pd.concat(kontrol_kayit.values()).to_csv(OUT / "gercek_kutu_kayitlari_kontrol.csv", index=False)
    # D3: YOLO imgsz ; D4: YOLO boyutu ; D5: FRCNN NMS  (eşik: ilgili ana modelin donmuş eşiği)
    tY = rapor["esikler"]["YOLO11n"]; tF = rapor["esikler"]["Faster R-CNN"]
    for ad, ekle, t in [(f"yolo11n_{s}", ("D3", {"imgsz": s}), tY) for s in [320, 640, 1280]] + \
                       [(f"yolo11{z}_640", ("D4", {"boyut": z}), tY) for z in "nsm"] + \
                       [(f"frcnn_nms{n}", ("D5", {"nms": n}), tF) for n in [0.3, 0.5, 0.7]]:
        f = T / f"{ad}_kontrol.json"
        if not f.exists(): print("eksik:", f); continue
        meta, p = tahmin_yukle(f"{ad}_kontrol")
        s_t, kay = degerlendir(p, gk, SINIF, 0.5, t); o = ozet(s_t); o["mAP50"] = ozet(degerlendir(p, gk, SINIF, 0.5, None)[0])["mAP50"]
        df = boyut_recall(kay)
        r = {**ekle[1], "mAP50": o["mAP50"], "P": o["P"], "R": o["R"], "FP": o["FP"], "FN": o["FN"],
             "R_kucuk": df[df.alan < KUCUK].bulundu.mean(), "R_ortulu": df[df.ortme >= ORTME_ESIK].bulundu.mean(),
             "ms_medyan_tum_kume": float(np.median([v["ms"] for v in p.values()]))}
        rapor[ekle[0]].append(r)
    for k in ["sinif", "boyut", "ortme", "pycoco", "D1", "D2", "D3", "D4", "D5"]:
        pd.DataFrame(rapor[k]).to_csv(OUT / f"{k}.csv", index=False)
    pd.DataFrame(rapor["ana"]).T.to_csv(OUT / "ana_karsilastirma.csv")
    json.dump(rapor, open(OUT / "rapor.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps(rapor["esikler"]), "\n", pd.DataFrame(rapor["ana"]).T.round(3))
