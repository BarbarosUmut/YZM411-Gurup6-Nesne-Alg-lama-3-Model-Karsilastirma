# Yapay zekâ beyanı

- **Araç:** Claude (Anthropic), Claude Code ortamında.
- **Kullanım amacı:** Kodun ilk sürümünü yazmak (src/*.py).
- **Etkilediği dosyalar:** `src/` altındaki tüm betikler.
- **Ekibimizin yaptıkları:** Kodun ileri sürümlerini yazdık, deneyleri Google Colab'da T4 GPU ile çalıştırdık, rapor ve slaytı  hazırladık, deneylerden önce tahmin dosyasını hazırladık, `bireysel_notlar/` dosyasını hazırladık.
- **Projeyi yaparken yararlandığımız kaynaklar:** mAP ve IoU eşlemesi nasıl hesaplanır sorusu için: ( https://www.digitalocean.com/community/tutorials/mean-average-precision ) ve ( https://www.kdnuggets.com/2021/03/evaluating-object-detection-models-using-mean-average-precision.html ) yararlanılmıştır. Modellerin karşılaştırması için: ( https://arxiv.org/html/2405.06911v2 ) ve ( https://blog.jetbrains.com/pycharm/2026/07/best-object-detection-models-for-machine-learning-in-2026/ ) yararlanılmıştır. DETR ile YOLO hız/doğruluk dengesi için: ( https://arxiv.org/pdf/2304.08069 ) yararlanılmıştır.
- **Nasıl doğrulandı:** IoU/eşleme/AP fonksiyonları el hesabıyla kontrol edilen küçük testlerle sınandı (`src/test_olcum.py`); kendi AP@0,5 değerimiz pycocotools ile karşılaştırıldı; kutuların orijinal görüntü ölçeğinde olduğu görüntü boyutuyla ve modeller arası tutarlılıkla kontrol edildi; ağırlık dosyalarının SHA-256 öneki dosya adındaki karma ile eşleşti.
