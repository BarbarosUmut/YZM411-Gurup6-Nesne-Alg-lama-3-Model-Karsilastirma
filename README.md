# Grup 6 – Kampüs Sahnesinde Nesne Algılama: Üç Model, Aynı Ölçüt
YZM411 Bilgisayarlı Görü, 12. hafta. Faster R-CNN, YOLO11 ve DETR, COCO 2017 val'den seçilen 300 kontrol görüntüsünde, kendi yazdığımız IoU eşlemesiyle karşılaştırıldı.

| Dosya | İçerik |
|---|---|
| `grup6_colab.ipynb` | Google Colab için tek başına çalışan defter: veriyi ve ağırlıkları kendisi indirir, önce GPU'yu dener, yoksa CPU ile devam eder |
| `RAPOR.md` | Rapor |
| `sonuclar/sonuc_tablosu.md` / `.csv` | Ortak kural 7 biçiminde sonuç tablosu |
| `tahminler.md` | Deney öncesi tahminler (ayrı commit) |
| `VERI_VE_LISANS.md` | Veri, model sürümleri, lisanslar, indirme adımı |
| `YAPAY_ZEKA_BEYANI.md` | Yapay zekâ beyanı ve şeffaflık raporu |
| `bireysel_notlar/` | Her üyenin yarım sayfalık notu |
| `src/` | `veri_sec.py`, `goruntu_indir.py`, `modeller.py`, `olcum.py` (IoU/eşleme/AP), `calistir.py`, `hiz.py`, `analiz.py`, `hata_ornekleri.py`, `sonuc_tablosu.py`, `test_olcum.py` |
| `veri/` | Görüntü kimlik listeleri ve alt küme etiketleri |
| `sonuclar/tahmin/` | Her model ve ayar için ham tahminler (JSON) |

**Özet (kontrol, 300 görüntü, CPU):** DETR mAP@0,5 0,709 / 573 ms; Faster R-CNN 0,688 / 1296 ms; YOLO11n 0,672 / 31 ms.

**Cihaz:** Kod önce GPU'yu dener, GPU yoksa ya da çalışmıyorsa CPU ile devam eder. `CIHAZ=cpu` ortam değişkeni CPU'ya zorlar.

**Python sürümü:** `src/sonuc_tablosu.py` Python 3.12 ister. Colab'da çalışır, eski sürümde hata verir. 
