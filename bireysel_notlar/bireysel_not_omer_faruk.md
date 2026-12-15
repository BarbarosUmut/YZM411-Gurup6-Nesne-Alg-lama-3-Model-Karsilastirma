# Bireysel not - Ömer Faruk Ünal - 230212056
**Seçtiğim deney:** D3 Giriş çözünürlüğü (YOLO resim boyutu 320 / 640 / 1280). Dosya: sonuclar/D3.csv, defter bölüm D3

**Önceki tahminim:** 1280'de küçük nesne recall'u 640'a göre en az 10 puan artacak, süre yaklaşık 3–4 kat uzayacak. 320'de küçük nesneler büyük ölçüde kaçırılacak.

**Ölçtüğüm sonuç (kontrol kümesi):**

- Resim boyutu 320: Küçük nesne recall 0,088, genel recall 0,437, örtülü recall 0,325, Precision 0,819 (FP 137, FN 799), mAP@0,5 0,457, medyan hız 17,3 ms/görüntü.

- Resim boyutu 640: Küçük nesne recall 0,319, genel recall 0,629, örtülü recall 0,529, Precision 0,789 (FP 239, FN 527), mAP@0,5 0,672, medyan hız 17,2 ms/görüntü.

- Resim boyutu 1280: Küçük nesne recall 0,480, genel recall 0,691, örtülü recall 0,603, Precision 0,671 (FP 481, FN 438), mAP@0,5 0,670, medyan hız 20,8 ms/görüntü.

**Tahmin kısmen tuttu:** 1280'de küçük nesne recall'ı 640'a göre 16,1 puan artarak (0,319 → 0,480) "en az 10 puan" beklentisini karşıladı ve 320'de küçük nesneler büyük ölçüde kaçırıldı (recall 0,088). Ancak 640'tan 1280'e geçerken medyan çıkarım süresi 17,2 ms'den 20,8 ms'ye çıkarak yalnızca yaklaşık 1,2 kat uzadı; dolayısıyla "yaklaşık 3–4 kat uzayacak" tahmini tutmadı.

**Açıklama:** Resim boyutu 320'ye düştüğünde küçük nesneler birkaç piksele sıkıştığı için modelin öznitelik haritalarında kayboluyor; bu nedenle küçük nesne recall'ı 0,088'e kadar düşüyor ve 799 nesne kaçırılıyor. T4 GPU'da küçük girdilerde süreyi sabit yük belirlediği için 320 (17,3 ms) ile 640 (17,2 ms) neredeyse aynı hızda çalıştı. Resim boyutu 1280 yapıldığında detaylar korunduğu için küçük nesnelerde recall 0,480'e, genel recall 0,691'e çıkıyor ve medyan süre 20,8 ms'ye yükseliyor. Ancak 1280 boyutunda yanlış pozitif (FP) sayısı 640'a göre iki katına çıkıp (239 → 481) Precision'ı 11,8 puan düşürdüğü için mAP@0,5 artmayıp 0,670'te kaldı. Hem mAP@0,5 (0,672) hem de hız (17,2 ms) açısından en dengeli ayar resim boyutu 640 oldu.

**Sonraki kontrol:** 640 ile 1280 arasındaki hız–recall dengesini daha net görmek için ara değer olarak resim boyutu 960'ı denerdim. Ayrıca resim boyutu 1280'de iki katına çıkan FP'lerin (481) arka plandaki gürültüden mi yoksa büyük nesnelerin parçalanarak tekrar tespit edilmesinden mi kaynaklandığını kontrol ederdim.
