# Bireysel not – Emiralp Boyunaga - 230212042
- **Seçtiğim deneyler:** D1 – Skor eşiği (0,3 / 0,5 / 0,7) ve D2 – IoU eşiği (0,3 / 0,5 / 0,7). Dosyalar: `sonuclar/D1.csv`, `sonuclar/D2.csv`, defter bölüm 10
- **Önceki tahminim (tahminler.md, commit <hash>):**
  - D1: Eşik 0,3'ten 0,7'ye çıkınca recall 15 puandan fazla düşecek, precision 10 puandan fazla artacak.
  - D2: IoU 0,7'de AP en az 15 puan düşecek; 0,3 ile 0,5 arası fark küçük olacak. En çok bicycle düşecek.
- **Ölçtüğüm sonuç (kontrol kümesi):**
  - D1: Precision her üç modelde 10 puandan fazla arttı. Recall ise yalnız YOLO11n'de 15 puandan fazla düştü (−28,8). Faster R-CNN'de −11,0, DETR'de −5,3 düştü. Tahminin yarısı tuttu.
  - D2: IoU 0,5'ten 0,7'ye çıkınca AP üç modelde de 17–19 puan düştü; bu kısım tuttu. 0,3 ile 0,5 arası fark 5–10 puan oldu. Bicycle en çok Faster R-CNN ve YOLO'da düştü, DETR'de 16.7 düştü.
- **Açıklama:** YOLO11n doğru kutulara genelde orta düzey skor veriyor; eşik yükselince bu kutular eleniyor ve recall hızla düşüyor. DETR doğru kutulara yüksek skor verdiği için recall az değişiyor. IoU 0,7 kutunun çok daha doğru yerleşmesini istiyor. Bisiklet gibi ince nesnelerde kutunun sınırı belirsiz olduğu için bu zor. Bicycle kutusu az olduğu için sınıf sonuçları birkaç kutuyla değişebiliyor.
- **Sonraki kontrol:** D1 için doğru ve yanlış kutuların skor dağılımına bakarak YOLO'nun doğru kutulara gerçekten orta skor verip vermediğini kontrol ederdim. D2 için IoU 0,7'deki düşüşü küçük, orta ve büyük nesnelere ayırıp düşüşün nereden geldiğine bakardım.
