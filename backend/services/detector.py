from ultralytics import YOLO
from backend.config import MODEL_PATH, DEVICE, CONFIDENCE_THRESHOLD, IMAGE_SIZE, MAX_DETECTIONS

LABEL_TRANSLATIONS = {
    "person": "orang",
    "bicycle": "sepeda",
    "car": "mobil",
    "motorcycle": "sepeda motor",
    "airplane": "pesawat",
    "bus": "bus",
    "train": "kereta",
    "truck": "truk",
    "boat": "perahu",
    "traffic light": "lampu lalu lintas",
    "fire hydrant": "hidran",
    "stop sign": "rambu berhenti",
    "parking meter": "meteran parkir",
    "bench": "bangku",
    "bird": "burung",
    "cat": "kucing",
    "dog": "anjing",
    "horse": "kuda",
    "sheep": "domba",
    "cow": "sapi",
    "elephant": "gajah",
    "bear": "beruang",
    "zebra": "zebra",
    "giraffe": "jerapah",
    "backpack": "tas ransel",
    "umbrella": "payung",
    "handbag": "tas tangan",
    "tie": "dasi",
    "suitcase": "koper",
    "frisbee": "frisbee",
    "skis": "papan ski",
    "snowboard": "papan seluncur salju",
    "sports ball": "bola",
    "kite": "layang-layang",
    "baseball bat": "tongkat bisbol",
    "baseball glove": "sarung tangan bisbol",
    "skateboard": "papan luncur",
    "surfboard": "papan selancar",
    "tennis racket": "raket tenis",
    "bottle": "botol",
    "wine glass": "gelas anggur",
    "cup": "cangkir",
    "fork": "garpu",
    "knife": "pisau",
    "spoon": "sendok",
    "bowl": "mangkuk",
    "banana": "pisang",
    "apple": "apel",
    "sandwich": "roti lapis",
    "orange": "jeruk",
    "broccoli": "brokoli",
    "carrot": "wortel",
    "hot dog": "hot dog",
    "pizza": "pizza",
    "donut": "donat",
    "cake": "kue",
    "chair": "kursi",
    "couch": "sofa",
    "potted plant": "tanaman pot",
    "bed": "tempat tidur",
    "dining table": "meja makan",
    "toilet": "toilet",
    "tv": "televisi",
    "laptop": "laptop",
    "mouse": "tetikus",
    "remote": "remot",
    "keyboard": "papan ketik",
    "cell phone": "ponsel",
    "microwave": "microwave",
    "oven": "oven",
    "toaster": "pemanggang roti",
    "sink": "wastafel",
    "refrigerator": "kulkas",
    "book": "buku",
    "clock": "jam",
    "vase": "vas",
    "scissors": "gunting",
    "teddy bear": "boneka beruang",
    "hair drier": "pengering rambut",
    "toothbrush": "sikat gigi",
    "animal": "hewan",
    "crosswalk": "zebra cross",
    "obstacle": "rintangan",
    "over-bridge": "jembatan penyeberangan",
    "pole": "tiang",
    "pothole": "lubang jalan",
    "railway": "rel kereta",
    "road-barrier": "pembatas jalan",
    "sidewalk": "trotoar",
    "stairs": "tangga",
    "traffic-light": "lampu lalu lintas",
    "traffic-sign": "rambu lalu lintas",
    "tree": "pohon",
    "vehicle": "kendaraan",
}


class ObjectDetector:
    """Satu instance YOLO untuk seluruh koneksi kamera."""

    def __init__(self):
        print("[NaviSight] Memuat YOLO11n...")
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model YOLO tidak ditemukan: {MODEL_PATH}")
        self.model = YOLO(str(MODEL_PATH))
        self.device = DEVICE
        print("[NaviSight] Model berhasil dimuat.")
        print(f"[NaviSight] Device: {self.device}")
        print(f"[NaviSight] Model: {MODEL_PATH}")

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            device=self.device,
            imgsz=IMAGE_SIZE,
            half=(self.device != "cpu"),
            max_det=MAX_DETECTIONS,
            verbose=False,
        )
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                raw_label = self.model.names[class_id]
                detections.append({
                    "label": LABEL_TRANSLATIONS.get(raw_label.lower(), raw_label),
                    "confidence": confidence,
                    "bbox": (x1, y1, x2, y2),
                })
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections
