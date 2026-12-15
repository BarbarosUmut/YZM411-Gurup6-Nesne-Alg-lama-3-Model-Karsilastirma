"""Ortak kural 6 / H4: kontrol kümesinden hata örneklerini otomatik seçip çizer.
Örnek 1: üç modelin birlikte en çok küçük nesne kaçırdığı görüntü.
Örnek 2: (1'den farklı) en çok örtülü kutu kaçırılan görüntü.
Örnek 3: donmuş eşikte en yüksek skorlu yanlış pozitif (FP).
Yeşil: bulunan gerçek kutu, kırmızı kesikli: kaçırılan gerçek kutu, turuncu: FP tahmin.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as pa
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
from analiz import gt_yukle, tahmin_yukle, SINIF, KUCUK, ORTME_ESIK
from olcum import iou, esle

ANA = {"Faster R-CNN": "frcnn_nms0.5", "YOLO11n": "yolo11n_640", "DETR": "detr"}

def fp_bul(p, g, t):
    """Donmuş eşikte FP olan tahminler: (skor, kutu, sınıf)."""
    out = []
    for c in SINIF:
        m = (p["labels"] == c) & (p["scores"] >= t)
        tp, s, _, _ = esle(p["boxes"][m], p["scores"][m], g["boxes"][g["labels"] == c])
        b = p["boxes"][m][np.argsort(-p["scores"][m], kind="stable")]
        out += [(float(si), bi, c) for si, bi, ti in zip(s, b, tp) if ti == 0]
    return out

def ciz(img_id, baslik, dosya, G, P, E, goruntuler):
    img = Image.open(Path(goruntuler) / f"{img_id:012d}.jpg")
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
    kay = pd.read_csv("sonuclar/gercek_kutu_kayitlari_kontrol.csv")
    for a, m in zip(ax, ANA):
        a.imshow(img); a.axis("off")
        k = kay[(kay.img_id == img_id) & (kay.model == m)]
        for _, r in k.iterrows():
            x1, y1, x2, y2 = json.loads(r.kutu) if isinstance(r.kutu, str) else r.kutu
            a.add_patch(pa.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2,
                                     ec="lime" if r.bulundu else "red", ls="-" if r.bulundu else "--"))
        fps = fp_bul(P[m][img_id], G[img_id], E[m])
        for s, b, c in fps:
            a.add_patch(pa.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=1.5, ec="orange"))
            a.text(b[0], b[1] - 2, f"{SINIF[c]} {s:.2f}", color="orange", fontsize=7)
        a.set_title(f"{m} (eşik {E[m]}): {int(k.bulundu.sum())}/{len(k)} bulundu, {len(fps)} FP", fontsize=11)
    fig.suptitle(f"{baslik} — {img_id:012d}.jpg", fontsize=13); fig.tight_layout()
    fig.savefig(dosya, dpi=110); plt.close(fig)

if __name__ == "__main__":
    gor = sys.argv[1] if len(sys.argv) > 1 else "goruntuler"
    G = gt_yukle("kontrol"); E = json.load(open("sonuclar/donmus_esikler.json"))
    P = {m: tahmin_yukle(f"{ad}_kontrol")[1] for m, ad in ANA.items()}
    kay = pd.read_csv("sonuclar/gercek_kutu_kayitlari_kontrol.csv")
    kac = kay[~kay.bulundu]
    k1 = kac[kac.alan < KUCUK].groupby("img_id").size().sort_values(ascending=False)
    i1 = int(k1.index[0])
    k2 = kac[(kac.ortme >= ORTME_ESIK) & (kac.img_id != i1)].groupby("img_id").size().sort_values(ascending=False)
    i2 = int(k2.index[0])
    en = max(((s, m, i, b, c) for m in ANA for i in P[m] for s, b, c in fp_bul(P[m][i], G[i], E[m])), key=lambda x: x[0])
    i3 = int(en[2])
    out = Path("sonuclar/hata_ornekleri"); out.mkdir(parents=True, exist_ok=True)
    secim = [(i1, f"Hata 1: küçük nesne kaçırma ({k1.iloc[0]} kaçırma, 3 model toplamı)", "hata1_kucuk_nesne.png"),
             (i2, f"Hata 2: örtülü nesne kaçırma ({k2.iloc[0]} kaçırma, 3 model toplamı)", "hata2_ortme.png"),
             (i3, f"Hata 3: en yüksek skorlu FP ({en[1]}, {SINIF[en[4]]}, skor {en[0]:.2f})", "hata3_yuksek_skorlu_fp.png")]
    for i, b, d in secim: ciz(i, b, out / d, G, P, E, gor)
    json.dump([{"img_id": i, "dosya": f"{i:012d}.jpg", "aciklama": b, "gorsel": d} for i, b, d in secim],
              open(out / "secim.json", "w"), ensure_ascii=False, indent=1)
    print(secim)
