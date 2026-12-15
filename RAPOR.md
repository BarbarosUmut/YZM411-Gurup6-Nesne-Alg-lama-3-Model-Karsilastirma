# Kampüs Sahnesinde Nesne Algılama: Üç Model, Aynı Ölçüt
**YZM411 Bilgisayarlı Görü – 12. hafta grup çalışması, Grup 6**

## 1. Amaç
Faster R-CNN, YOLO ve DETR hazır modelleri aynı veri ve aynı donanımda, kendi yazdığımız IoU eşlemesiyle karşılaştırıldı (H1). Skor eşiğinin precision/recall'a etkisi (H2), hız ve AP (H3), küçük nesne ve örtme hataları (H4) ölçüldü. Model eğitilmedi.

## 2. Veri ve yöntem
- **Veri:** COCO 2017 val, yalnız person / bicycle / car; `iscrowd = 1` etiketler atıldı. Uygun 2889 görüntüden **seed = 42** ile 100 geliştirme + 300 kontrol görüntüsü seçildi (`src/veri_sec.py`, kimlikler `veri/*_ids.txt`). Kontrol kümesinde 1189 person, 32 bicycle, 198 car kutusu var; geliştirmede yalnız 6 bicycle kutusu olduğu için bicycle sonuçları oynaktır.
- **Modeller:** torchvision Faster R-CNN R50-FPN (COCO_V1), Ultralytics YOLO11n (imgsz 640), Hugging Face `facebook/detr-resnet-50`. Sürüm, karma ve lisanslar `VERI_VE_LISANS.md`'de.
- **Hazır model kontrolü (slayt 69):** ön işleme her ağırlığın kendi dönüşümüyle yapıldı; sınıf eşlemesi her modelin kendi sınıf adından COCO adına yapıldı (torchvision/DETR 91'lik COCO id, YOLO 80'lik indeks); `.eval()` ve `torch.inference_mode()` kullanıldı; üç modelin kutusu da orijinal görüntü pikselinde döndü (aynı kişi için modeller arası IoU 0,90–0,97); modellerde maske çıktısı yok, skor sürekli güven değeri. Ayrıntı ve doğrulama hücreleri defterin 2. bölümünde.
- **Eşleme (H1, `src/olcum.py`):** her görüntü ve sınıfta tahminler skora göre sıralanır, her tahmin eşlenmemiş gerçek kutular arasında en yüksek IoU'lu olana IoU ≥ 0,50 ise bire bir eşlenir. AP, eşiksiz PR eğrisinden tüm noktalı enterpolasyonla hesaplanır. Birim testleri `src/test_olcum.py`.
- **Eşik seçimi:** her model için skor eşiği **yalnız geliştirme kümesinde**, birleşik F1'i en büyük yapan değer olarak seçildi ve donduruldu: Faster R-CNN 0,80; YOLO11n 0,25; DETR 0,90. Bütün sayılar kontrol kümesindendir.
- **Donanım:** Google Colab, GPU çalışma ortamı: NVIDIA Tesla T4 GPU, Intel Xeon @ 2,00 GHz (2 çekirdek), PyTorch 2.14.1 (CUDA 13.0, 2 iş parçacığı). Bütün çıkarımlar ve hız ölçümleri GPU'da (`cuda`), tek görüntülük grupla yapıldı. Hız: 10 görüntü ısınma, ardından kontrol kümesinin ilk 50 görüntüsünde görüntü başına süre medyanı (ön işleme + ileri geçiş + son işleme).

## 3. Sonuçlar (kontrol kümesi, 300 görüntü)

### 3.1 Ana karşılaştırma (H1, H3)
| Model | Eşik | Precision | Recall | F1 | mAP@0,5 (kendi) | mAP@0,5 (pycocotools) | ms/görüntü |
|---|---|---|---|---|---|---|---|
| Faster R-CNN R50-FPN | 0,80 | 0,810 | 0,660 | 0,727 | 0,688 | 0,687 | 120,0 |
| YOLO11n (640) | 0,25 | 0,789 | 0,629 | 0,700 | 0,672 | 0,671 | **18,8** |
| DETR R50 | 0,90 | **0,818** | **0,667** | **0,735** | **0,709** | 0,707 | 105,5 |

Sınıf bazında AP@0,5 (kendi): Faster R-CNN person 0,781 / bicycle 0,629 / car 0,655; YOLO11n 0,722 / 0,668 / 0,625; DETR 0,756 / 0,706 / 0,666.

**Yorum:** Doğrulukta DETR biraz önde, Faster R-CNN ikinci, YOLO11n üçüncü; ama aralık yalnız 3,7 AP puanı. Hızda fark belirgin ama beklediğimizden küçük: T4 GPU'da YOLO11n Faster R-CNN'den yaklaşık 6,4 kat, DETR'den 5,6 kat hızlı. Doğruluk başına hız açısından YOLO ailesi en verimli seçenek; D4'te YOLO11m'in (22,1 ms) 0,745 mAP ile üç ana modeli de geçtiği görülüyor.

### 3.2 pycocotools karşılaştırması (Adım 4)
Kendi AP'miz pycocotools'tan 0,0009–0,0020 yüksek. Eşleme ve tahminler aynı olduğu için fark enterpolasyondan gelir: pycocotools precision'ı 101 sabit recall noktasında örnekler, biz her recall adımında tam alanı topluyoruz. Sınıf bazında fark ≤ 0,003.

### 3.3 Skor eşiği (H2, D1)
Eşik yükseldikçe precision artıp recall düşüyor; ama modellerin skor ölçekleri farklı. YOLO11n'de 0,3 → 0,7 geçişinde recall 0,602 → 0,314'e düşüyor (FP 174 → 12). Faster R-CNN ve DETR düşük skorlu çok sayıda kopya kutu üretiyor: 0,3'te precision 0,48 ve 0,41. Bu yüzden onların en iyi eşiği yüksek (0,8 / 0,9) çıktı. **Sonuç:** "0,5 eşiği" modeller arasında eşdeğer değil; eşik her model için ayrı seçilmeli.

### 3.4 Nesne boyutu (H4, Adım 6)
| Recall | küçük < 32² (n=523) | orta 32²–96² (n=500) | büyük > 96² (n=396) |
|---|---|---|---|
| Faster R-CNN | 0,413 | 0,712 | 0,919 |
| YOLO11n | **0,319** | 0,710 | 0,934 |
| DETR | 0,403 | 0,752 | 0,907 |

Küçük nesneleri en çok **YOLO11n (640)** kaçırıyor; büyük nesnelerde ise en iyisi o. Kutuların %37'si küçük, bu yüzden toplam recall'u en çok küçük nesneler belirliyor. D3'te YOLO11n'i 1280'de çalıştırmak küçük nesne recall'unu 0,319 → 0,480'e çıkardı (diğer iki modeli geçti), ama FP sayısı ikiye katlandı (239 → 481) ve mAP değişmedi (0,672 → 0,670). GPU'da süre ise neredeyse aynı kaldı (18,8 → 18,3 ms).

### 3.5 Örtme (H4)
COCO'da örtme etiketi yok. Vekil ölçü olarak kutusunun en az %30'u başka bir gerçek kutuyla kesişen nesneleri "örtülü" saydık (446 kutu). Recall örtülü / örtülmemiş: Faster R-CNN 0,543 / 0,713; YOLO11n 0,529 / 0,674; DETR 0,574 / 0,709. Üç modelde de düşüş 13–17 puan. NMS kullanmayan DETR örtülü nesnelerde en iyi (düşüş 13,5 puan). D5'te Faster R-CNN NMS eşiğini 0,5 → 0,7 yapmak örtülü recall'u yalnız 0,543 → 0,565'e çıkardı, FP'yi ise 220 → 411'e taşıdı.

### 3.6 Tek değişkenli deneyler (D1–D5)
| Deney | Değişken | Sonuç (kontrol) |
|---|---|---|
| D1 | Skor eşiği 0,3/0,5/0,7 | YOLO11n P 0,831/0,933/0,974; R 0,602/0,463/0,314 (diğer modeller 3.3'te) |
| D2 | Eşleme IoU 0,3/0,5/0,7 | mAP FRCNN 0,759/0,688/0,497; YOLO11n 0,725/0,672/0,481; DETR 0,805/0,709/0,536 |
| D3 | YOLO11n imgsz 320/640/1280 | mAP 0,457/0,672/0,670; küçük R 0,088/0,319/0,480; 17,8/18,8/18,3 ms |
| D4 | YOLO11 n/s/m | mAP 0,672/0,723/0,745; 18,8/12,6/22,1 ms |
| D5 | FRCNN NMS 0,3/0,5/0,7 | FP 188/220/411; R 0,648/0,660/0,672; örtülü R 0,513/0,543/0,565 |

D2'de IoU 0,7'de mAP üç modelde de 17–19 puan düşüyor: kutuların önemli kısmı nesneyi bulup sınırını tam oturtamıyor. DETR 0,3'te en yüksek değere çıkıyor (0,805); bu da DETR'in "nesneyi buldu ama kutu gevşek" türü hatalarının daha çok olduğunu gösteriyor.

### 3.7 Tahminlerle karşılaştırma
| Tahmin | Ölçülen | Tuttu mu? |
|---|---|---|
| AP sıralaması FRCNN ≈ DETR > YOLO11n, fark < 10 puan | DETR 0,709 > FRCNN 0,688 > YOLO 0,672 | Evet |
| YOLO11n en az 10 kat hızlı | 5,6–6,4 kat (T4 GPU) | Hayır |
| pycocotools farkı < 0,01 | ≤ 0,002 | Evet |
| Küçük nesne recall'u < %50, en kötü YOLO; büyükte > %90 | 0,32–0,41; YOLO en kötü; 0,91–0,93 | Evet |
| Örtülüde ≥ 10 puan düşüş, DETR'de daha az | 13–17 puan; DETR'de en az | Evet |
| D3: 1280'de küçük recall +10 puan, süre 3–4 kat | +16 puan, süre ≈ 1,0 kat (T4 GPU) | Kısmen |
| D4: n→m +8–12 puan, süre 4–5 kat | +7,3 puan, 1,2 kat (T4 GPU) | Hayır (yalnız sıralama tuttu) |
| D5: NMS 0,7'de FP ↑, örtülü R ↑ | FP +87 %, örtülü R +2,2 puan | Evet (etki küçük) |
| H1: recall person > car > bicycle | FRCNN ve YOLO'da bicycle ≈ car | Kısmen |

## 4. Hata incelemesi (ortak kural 6)
Örnekler kural tabanlı olarak otomatik seçildi (`src/hata_ornekleri.py`); görseller `sonuclar/hata_ornekleri/`.

1. **`000000052412.jpg`, havadan otopark (küçük nesne).** Etiketli 13 araba var; üç model de birini bile bulamadı. **Olası neden:** arabalar 10–20 piksel boyunda. Ayrıca görüntüde yüzlerce araba olduğu halde yalnız 13'ü etiketli, bu yüzden Faster R-CNN'in 9 "FP"sinin bir kısmı aslında etiketsiz arabalar. **Azaltma yöntemi:** daha yüksek giriş çözünürlüğü veya döşemeli (tiled) çıkarım. **Sonraki kontrol:** YOLO11n imgsz 1280. Bütün kümede küçük nesne recall'u 0,319 → 0,480'e çıktı. Bu görüntüde ise 0/13 kaldı, FP 1 → 5 oldu. Bu nesneler 1280'de bile çok küçük; döşemeli çıkarım denenmeli.
2. **`000000448263.jpg`, beyzbol tribünü (örtme).** Ön plandaki iki kişi bulundu, arkadaki 11 kişi kaçırıldı. **Olası neden:** tribündeki kişiler hem küçük hem birbirini örtüyor, arka plan bulanık. **Azaltma yöntemi:** NMS eşiğini gevşetmek veya NMS kullanmayan model. **Sonraki kontrol:** Faster R-CNN NMS 0,7. Bütün kümede örtülü recall 0,543 → 0,565'e çıktı. Bu görüntüde 2/13 kaldı, FP 1 → 2 oldu. Buradaki darboğaz NMS değil, çözünürlük ve bulanıklık.
3. **`000000045550.jpg`, en yüksek skorlu FP (DETR, person, 1,00).** Arka planda açıkça görünen bir kişi etiketlenmemiş. Üç model de onu yüksek skorla buluyor. Bu bir model hatası değil, **etiket eksikliği**. Ölçütlerimiz bu tür durumlarda precision'ı olduğundan düşük gösteriyor.

## 5. Sınırlar
- 300 görüntü ve özellikle 32 bicycle kutusu küçük bir örnek; sınıf bazında ±0,05'lik farklar anlamlı olmayabilir. Güven aralığı hesaplanmadı.
- Hız yalnız bir GPU'da (Colab T4) ve tek görüntülük grupla ölçüldü. Bu ölçekte ön/son işleme ve GPU'ya veri aktarımı gibi sabit maliyetler baskın olduğu için model boyutu ve çözünürlük süreyi az etkiliyor; ölçüm de gürültülü (YOLO11n 640 için çeyrekler arası aralık 14–24 ms, bu yüzden YOLO11s'in n'den hızlı görünmesi anlamlı değil). CPU'da veya toplu çıkarımda oranlar farklı olur.
- Örtme ölçüsü vekildir (kutu kesişimi). Gerçek örtme etiketi değildir.
- COCO etiket eksiklikleri FP sayısını şişiriyor (Hata 1 ve 3).
- Boyut grupları kutu alanına (w·h) göre; pycocotools ise segmentasyon alanını kullanır, bu yüzden COCO'nun small/medium/large sayılarıyla birebir aynı değildir.

## 6. Sonuç
Aynı ölçütle, aynı 300 görüntüde DETR en yüksek doğruluğu verdi (mAP@0,5 0,709). Faster R-CNN 0,688 ile ikinci, YOLO11n 0,672 ile üçüncü oldu. YOLO11n ise T4 GPU'da 5,6–6,4 kat daha hızlı. Üç modelin ortak zayıflığı küçük ve örtülü nesneler. Küçük nesnelerde en etkili düzeltme çözünürlüğü artırmak oldu (+16 puan recall), ama bunun bedeli FP artışı oldu; GPU'da süre neredeyse değişmedi. NMS'i gevşetmenin örtmeye etkisi küçük kaldı. Skor eşiği modele özgüdür ve geliştirme kümesinde seçilmelidir.

## 7. Yeniden üretme
```bash
pip install torch torchvision ultralytics transformers timm pycocotools pandas matplotlib tabulate
python src/veri_sec.py --ann annotations/instances_val2017.json --out veri
python src/goruntu_indir.py veri/gelistirme_ids.txt veri/kontrol_ids.txt --out goruntuler
# ağırlıklar: agirlik/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth, agirlik/detr/{config.json,pytorch_model.bin}
jupyter nbconvert --to notebook --execute grup6_colab.ipynb   # CALISTIR=True ile tüm çıkarımlar baştan
```
