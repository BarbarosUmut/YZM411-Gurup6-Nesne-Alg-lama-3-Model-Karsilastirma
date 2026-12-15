"""Adım 1: COCO 2017 val'den person/bicycle/car içeren görüntüleri tohumla seç.

Kullanım: python src/veri_sec.py --ann <instances_val2017.json> --out veri/
Çıktı: veri/gelistirme_ids.txt (100), veri/kontrol_ids.txt (300), veri/gt_<küme>.json
"""
import argparse, json, random
from pathlib import Path

SINIFLAR = {1: "person", 2: "bicycle", 3: "car"}  # COCO category_id -> ad
SEED = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", default="veri")
    a = ap.parse_args()
    coco = json.load(open(a.ann))
    for c in coco["categories"]:
        if c["id"] in SINIFLAR:
            assert c["name"] == SINIFLAR[c["id"]], c  # sınıf sözlüğü kontrolü
    # iscrowd=1 etiketleri dışarıda bırak
    anns = [x for x in coco["annotations"] if x["category_id"] in SINIFLAR and x["iscrowd"] == 0]
    ids = sorted({x["image_id"] for x in anns})
    rng = random.Random(SEED)
    secim = rng.sample(ids, 400)
    kumeler = {"gelistirme": sorted(secim[:100]), "kontrol": sorted(secim[100:])}
    imgs = {im["id"]: im for im in coco["images"]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for ad, kid in kumeler.items():
        (out / f"{ad}_ids.txt").write_text("\n".join(map(str, kid)) + "\n")
        s = set(kid)
        sub = {
            "info": coco["info"], "licenses": coco["licenses"],
            "categories": [c for c in coco["categories"] if c["id"] in SINIFLAR],
            "images": [imgs[i] for i in kid],
            "annotations": [x for x in anns if x["image_id"] in s],
        }
        json.dump(sub, open(out / f"gt_{ad}.json", "w"))
        n = {k: sum(1 for x in sub["annotations"] if x["category_id"] == k) for k in SINIFLAR}
        print(ad, len(kid), "görüntü; kutular:", {SINIFLAR[k]: v for k, v in n.items()})
    print("Uygun görüntü sayısı:", len(ids), "seed:", SEED)

if __name__ == "__main__":
    main()
