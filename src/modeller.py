"""Adım 2: Üç hazır modelin ortak arayüzü. Her model `tahmin(pil_goruntu)` ile
orijinal görüntü ölçeğinde [x1,y1,x2,y2] kutu, skor ve COCO category_id döndürür.
Sınıf eşlemesi her modelin KENDİ sınıf adları üzerinden COCO adlarına yapılır (sabit indeks varsayılmaz).
"""
import numpy as np, torch
from pathlib import Path

COCO_AD2ID = {"person": 1, "bicycle": 2, "car": 3}
MIN_SKOR = 0.001   # AP için eşiksiz eğri: ham çıktının neredeyse tamamı tutulur
MAX_DET = 100      # COCO maxDets=100 ile aynı
import os

def cihaz_sec():
    """Önce GPU'yu dener; GPU yoksa ya da çalışmıyorsa CPU ile devam eder.
    İstenirse CIHAZ=cpu ortam değişkeniyle CPU'ya zorlanabilir (örn. adil CPU hız ölçümü için)."""
    istek = os.environ.get("CIHAZ", "").lower()
    if istek == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            (torch.ones(1, device="cuda") * 2).item()   # GPU gerçekten çalışıyor mu?
            return "cuda"
        except Exception as e:
            print(f"[uyarı] GPU görünüyor ama kullanılamadı ({e}); CPU ile devam ediliyor.")
    elif istek == "cuda":
        print("[uyarı] GPU istendi ama ortamda GPU yok; CPU ile devam ediliyor.")
    return "cpu"

DEVICE = cihaz_sec()
print(f"[modeller] cihaz: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))

def _sec(boxes, scores, labels_ad):
    ids = np.array([COCO_AD2ID.get(a, -1) for a in labels_ad], int)
    m = ids > 0
    b = np.asarray(boxes, float).reshape(-1, 4)[m]; s = np.asarray(scores, float)[m]; l = ids[m]
    o = np.argsort(-s)[:MAX_DET]
    return {"boxes": b[o], "scores": s[o], "labels": l[o]}

class FasterRCNN:
    """torchvision fasterrcnn_resnet50_fpn, ağırlık COCO_V1 (fasterrcnn_resnet50_fpn_coco-258fb6c6.pth)."""
    def __init__(self, agirlik_yolu="auto", nms=0.5):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
        W = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91,
                                             box_score_thresh=MIN_SKOR, box_nms_thresh=nms,
                                             box_detections_per_img=MAX_DET)
        if agirlik_yolu in (None, "auto"):   # internet varsa (Colab) torchvision kendisi indirir
            sd = W.get_state_dict(progress=False, check_hash=True)
        else:
            sd = torch.load(agirlik_yolu, map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)
        self.model.eval().to(DEVICE)                       # eval: BatchNorm/Dropout çıkarım modunda
        self.on_islem = W.transforms()          # ağırlıkla gelen ön işleme: PIL -> float [0,1]; normalize+resize modelin içinde
        self.siniflar = W.meta["categories"]    # indeks = COCO category_id (91'lik, 'N/A' boşluklu)
        self.ad = f"Faster R-CNN R50-FPN (nms={nms})"

    @torch.inference_mode()
    def tahmin(self, img):
        x = self.on_islem(img).to(DEVICE)
        out = {k: v.cpu() for k, v in self.model([x])[0].items()}   # kutular orijinal ölçeğe geri ölçeklenmiş döner
        return _sec(out["boxes"].numpy(), out["scores"].numpy(), [self.siniflar[i] for i in out["labels"].tolist()])

class YOLO:
    """Ultralytics YOLO11 (COCO ön eğitimli). Ön işleme (letterbox, /255) Ultralytics içinde."""
    def __init__(self, agirlik="yolo11n.pt", imgsz=640):
        from ultralytics import YOLO as _Y
        self.model = _Y(agirlik); self.imgsz = imgsz
        self.siniflar = self.model.names        # {0:'person', 1:'bicycle', 2:'car', ...} 80 sınıf
        self.ad = f"{Path(agirlik).stem} (imgsz={imgsz})"

    def tahmin(self, img):
        # predict() kendi içinde eval + inference_mode kullanır; NMS iou=0.7 (Ultralytics varsayılanı)
        r = self.model.predict(np.asarray(img)[:, :, ::-1], imgsz=self.imgsz, conf=MIN_SKOR, iou=0.7,
                               max_det=300, device=DEVICE, verbose=False)[0]
        b = r.boxes                              # xyxy orijinal görüntü ölçeğinde (letterbox geri alınmış)
        return _sec(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), [self.siniflar[int(i)] for i in b.cls.tolist()])

class DETR:
    """Hugging Face facebook/detr-resnet-50 (yerel dosyadan)."""
    def __init__(self, klasor="facebook/detr-resnet-50"):   # yerel klasör ya da Hugging Face kimliği
        from transformers import DetrForObjectDetection, DetrImageProcessor
        # Omurga (ResNet-50) ağırlıkları da checkpoint içinde; yükleme raporunda eksik anahtar olmamalı
        self.model = DetrForObjectDetection.from_pretrained(klasor).eval().to(DEVICE)
        # Model kartındaki işlemci ayarları: kısa kenar 800, uzun kenar ≤1333, ImageNet ortalama/std
        self.isl = DetrImageProcessor(size={"shortest_edge": 800, "longest_edge": 1333})
        self.siniflar = self.model.config.id2label  # indeks = COCO category_id
        self.ad = "DETR R50 (facebook/detr-resnet-50)"

    @torch.inference_mode()
    def tahmin(self, img):
        x = self.isl(images=img, return_tensors="pt").to(DEVICE)
        out = self.model(**x)
        # target_sizes=(h,w) -> kutular normalize cxcywh'den orijinal piksel xyxy'ye çevrilir
        r = {k: v.cpu() for k, v in self.isl.post_process_object_detection(out, threshold=MIN_SKOR, target_sizes=[img.size[::-1]])[0].items()}
        return _sec(r["boxes"].numpy(), r["scores"].numpy(), [self.siniflar[int(i)] for i in r["labels"].tolist()])
