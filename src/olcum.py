"""H1 + Adım 3-4: Kendi yazdığımız IoU, bire bir eşleme, precision/recall ve AP@IoU.

Kutular her yerde [x1, y1, x2, y2] (orijinal görüntü pikseli) biçimindedir.
"""
import numpy as np

def iou(a, b):
    """a: (N,4), b: (M,4) -> (N,M) IoU matrisi."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)

def esle(pred_boxes, pred_scores, gt_boxes, iou_esik=0.5):
    """Tek görüntü + tek sınıf. Tahminler skora göre azalan sırada gezilir; her tahmin,
    henüz eşlenmemiş gerçek kutular arasından en yüksek IoU'lu olanla (IoU >= eşik) eşlenir.
    Dönüş: tp (tahmin başına 0/1, skor sırasında), skorlar (sıralı), gt_eslendi (gerçek kutu başına bool),
    gt_iou (her gerçek kutunun eşlendiği IoU, yoksa 0)."""
    order = np.argsort(-np.asarray(pred_scores, float), kind="stable")
    pb = np.asarray(pred_boxes, float).reshape(-1, 4)[order]; ps = np.asarray(pred_scores, float)[order]
    gb = np.asarray(gt_boxes, float).reshape(-1, 4)
    tp = np.zeros(len(pb), int); used = np.zeros(len(gb), bool); gt_iou = np.zeros(len(gb))
    if len(pb) and len(gb):
        M = iou(pb, gb)
        for i in range(len(pb)):
            cand = np.where(~used, M[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_esik:
                tp[i] = 1; used[j] = True; gt_iou[j] = cand[j]
    return tp, ps, used, gt_iou

def ap_hesapla(tp, skor, n_gt):
    """Eşiksiz, skora göre sıralı PR eğrisinden AP (tüm noktalı enterpolasyon, VOC2010+ tarzı).
    Precision eğrisi sağdan sola monoton yapılır, recall adımları boyunca alan toplanır."""
    if n_gt == 0:
        return float("nan"), np.array([]), np.array([])
    order = np.argsort(-np.asarray(skor), kind="stable")
    tp = np.asarray(tp)[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), rec, prec

def degerlendir(tahmin, gt, siniflar, iou_esik=0.5, skor_esik=None):
    """tahmin: {img_id: {"boxes":(N,4), "scores":(N,), "labels":(N,)}}
    gt: {img_id: {"boxes":(M,4), "labels":(M,), "areas":(M,)}}
    skor_esik=None -> eşiksiz (AP için); sayı verilirse altındaki tahminler atılır (P/R için).
    Dönüş: sınıf bazında sözlük (TP, FP, FN, precision, recall, AP) + gerçek kutu kayıtları."""
    sonuc = {}; kayit = []
    for c in siniflar:
        tps, skorlar, n_gt = [], [], 0
        for img_id, g in gt.items():
            gm = g["labels"] == c; gb = g["boxes"][gm]
            p = tahmin.get(img_id)
            if p is not None:
                pm = p["labels"] == c
                if skor_esik is not None:
                    pm &= p["scores"] >= skor_esik
                pb, ps = p["boxes"][pm], p["scores"][pm]
            else:
                pb, ps = np.zeros((0, 4)), np.zeros(0)
            tp, s, used, gi = esle(pb, ps, gb, iou_esik)
            tps.append(tp); skorlar.append(s); n_gt += len(gb)
            for k, (u, ar) in enumerate(zip(used, g["areas"][gm])):
                kayit.append({"img_id": img_id, "sinif": c, "alan": float(ar), "bulundu": bool(u),
                              "kutu": gb[k].tolist(), "ortme": float(g["ortme"][gm][k]) if "ortme" in g else 0.0})
        tp = np.concatenate(tps) if tps else np.zeros(0); s = np.concatenate(skorlar) if skorlar else np.zeros(0)
        TP = int(tp.sum()); FP = int(len(tp) - TP); FN = n_gt - TP
        ap, _, _ = ap_hesapla(tp, s, n_gt)
        sonuc[c] = {"TP": TP, "FP": FP, "FN": FN, "n_gt": n_gt,
                    "precision": TP / max(TP + FP, 1), "recall": TP / max(n_gt, 1), "AP": ap,
                    "_tp": tp, "_skor": s}
    return sonuc, kayit
