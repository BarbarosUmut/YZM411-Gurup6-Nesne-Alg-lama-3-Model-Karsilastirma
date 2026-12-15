# Veri, model kaynakları ve lisans notu

## Veri
- **COCO 2017 val** – https://cocodataset.org. Etiketler: CC BY 4.0. Görüntüler: Flickr kullanım koşullarına tabidir.
- Yalnız `person` (id 1), `bicycle` (id 2), `car` (id 3); `iscrowd = 1` olan etiketler dışarıda bırakıldı.
- Seçim: bu üç sınıftan en az birini içeren 2889 görüntüden `random.Random(42).sample(…, 400)`; ilk 100 geliştirme, kalan 300 kontrol.
  Kimlik listeleri: `veri/gelistirme_ids.txt`, `veri/kontrol_ids.txt`. Alt küme etiketleri: `veri/gt_*.json` (CC BY 4.0, COCO'ya atıfla).
- **Görüntüler depoya yüklenmez.** İndirmek için: `python src/goruntu_indir.py veri/gelistirme_ids.txt veri/kontrol_ids.txt --out goruntuler/`
  (adres: `images.cocodataset.org/val2017/<id>.jpg`, burada S3 yansısı kullanıldı). Etiket dosyası:
  `annotations_trainval2017.zip` içindeki `instances_val2017.json`.
- Hata örneği görselleri (`sonuclar/hata_ornekleri/*.png`) COCO görüntülerini içerir; depo herkese açıksa bunları depoya koymayın, yalnız slaytta kullanın.

## Modeller
| Model | Kaynak | Sürüm / ağırlık | Lisans |
|---|---|---|---|
| Faster R-CNN ResNet-50 FPN | torchvision `fasterrcnn_resnet50_fpn`, `FasterRCNN_ResNet50_FPN_Weights.COCO_V1` | torchvision 0.29.2; `fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` (SHA-256 258fb6c638b15964…) | Kod BSD-3-Clause (torchvision) |
| YOLO11n / s / m | Ultralytics, github.com/ultralytics/assets releases v8.4.0 | ultralytics 8.4.234; yolo11n.pt (SHA-256 d5ffc1a6…), yolo11s.pt (0ebbc80d…), yolo11m.pt (85a76fe8…) | AGPL-3.0 |
| DETR ResNet-50 | Hugging Face `facebook/detr-resnet-50` | transformers 5.27.1; `pytorch_model.bin` (SHA-256 ad66024f…), `config.json` | Apache-2.0 |

Diğer yazılımlar: PyTorch 2.15.0 (BSD-3), pycocotools 2.0.11 (BSD-2), timm 1.0.32 (Apache-2.0), numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2.

Makalelerde veya model sayfalarında bildirilen COCO AP değerleri bu çalışmada kullanılmamıştır; tüm sayılar kendi 300 görüntülük kontrol kümemizde ölçülmüştür.
