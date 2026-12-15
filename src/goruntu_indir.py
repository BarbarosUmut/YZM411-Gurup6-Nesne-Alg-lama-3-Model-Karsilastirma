"""Seçilen görüntü kimliklerini COCO sunucusundan indirir (görüntüler depoya yüklenmez).
Kullanım: python src/goruntu_indir.py veri/gelistirme_ids.txt veri/kontrol_ids.txt --out goruntuler/
"""
import argparse, concurrent.futures as cf, urllib.request
from pathlib import Path
URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{:012d}.jpg"  # = images.cocodataset.org

def indir(i, out):
    p = out / f"{i:012d}.jpg"
    if not p.exists():
        urllib.request.urlretrieve(URL.format(i), p)
    return p

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("listeler", nargs="+"); ap.add_argument("--out", default="goruntuler")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ids = [int(l) for f in a.listeler for l in open(f) if l.strip()]
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda i: indir(i, out), ids))
    print(len(ids), "görüntü hazır:", out)
