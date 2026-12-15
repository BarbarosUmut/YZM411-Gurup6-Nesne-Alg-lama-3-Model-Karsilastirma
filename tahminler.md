# Deney öncesi tahminler (Grup 6)

Bu dosya hiçbir sonuç incelenmeden, analiz kodu çalıştırılmadan önce yazıldı.
| Deney | Tahmin  |
|---|---|
| D1 – Skor eşiği 0,3/0,5/0,7 (Emiralp BOYUNAGA) | 0,3'ten 0,7'ye çıkınca recall 15 puandan fazla düşecek, precision 10 puandan fazla artacak. |
| D2 – IoU 0,3/0,5/0,7 (Emiralp BOYUNAGA) | IoU 0,7'de AP belirgin düşecek (≥15 puan), 0,3 ile 0,5 arası fark küçük kalacak. En çok düşen sınıf bicycle olacak. |
| D3 – YOLO imgsz 320/640/1280 (Ömer Faruk ÜNAL) | 1280'de küçük nesne recall'u 640'a göre en az 10 puan artacak, süre yaklaşık 3-4 kat uzayacak. 320'de küçük nesneler büyük ölçüde kaçırılacak. |
| D4 – YOLO n/s/m (Umut Barbaros BABAHAN) | AP n→s→m sırasıyla artacak (n→m arası 8-12 puan); süre m'de n'nin 4-5 katı olacak. |
| D5 – FRCNN NMS 0,3/0,5/0,7 (Muhammed Tayyib Şen) | box_nms_thresh değeri 0,3 → 0,5 → 0,7 yönünde arttıkça silinen kutu oranı azalacaktır. Buna bağlı olarak 0,3'te daha fazla kutu elendiği için FP düşse de yan yana/örtülü nesneler bastırılıp genel ve örtülü recall azalacak; 0,7'de ise daha az kutu silindiği için örtülü nesnelerde recall artarken aynı nesne üzerindeki fazladan kutular nedeniyle FP sayısı yükselecektir. |
| Hata kontrolü 1 (küçük nesne) | YOLO imgsz 1280 ile küçük nesne recall'u artacak ama küçük nesne FP'leri de artacak. |
| Hata kontrolü 2 (örtme) | Faster R-CNN NMS 0,7 ile örtülü kutularda recall artacak. |
