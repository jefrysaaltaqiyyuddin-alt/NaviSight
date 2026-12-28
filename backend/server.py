
import asyncio
import time
import tempfile
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.config import DEVICE
from backend.services.detector import ObjectDetector
from backend.services.scene_analyzer import SceneAnalyzer
from backend.services.navigation_service import NavigationService


app = FastAPI(title="NaviSight API", version="2.0.0")

BASE_DIR = Path(__file__).resolve().parent.parent
MOBILE_PAGE = BASE_DIR / "mobile" / "index.html"
MOBILE_LOGO = BASE_DIR / "mobile" / "logo.png"

detector = None
analyzer = SceneAnalyzer()
navigation = NavigationService()
latest_location = None

inference_lock = asyncio.Lock()

whisper_model = None
whisper_model_lock = threading.Lock()


class LocationRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accuracy: float | None = Field(default=None, ge=0)


class RouteRequest(BaseModel):
    start_latitude: float = Field(ge=-90, le=90)
    start_longitude: float = Field(ge=-180, le=180)
    destination_latitude: float = Field(ge=-90, le=90)
    destination_longitude: float = Field(ge=-180, le=180)


@app.on_event("startup")
async def startup_event():
    global detector

    detector = await run_in_threadpool(ObjectDetector)

    print("[NaviSight] Backend siap.")
    print(f"[NaviSight] Device: {DEVICE}")


@app.get("/")
async def home():
    if not MOBILE_PAGE.is_file():
        raise HTTPException(
            status_code=500,
            detail="mobile/index.html tidak ditemukan."
        )

    return FileResponse(MOBILE_PAGE)


@app.get("/logo.png")
async def logo():
    if not MOBILE_LOGO.is_file():
        raise HTTPException(status_code=404, detail="Logo tidak ditemukan.")
    return FileResponse(MOBILE_LOGO, media_type="image/png")


@app.get("/health")
async def health():
    return {
        "status": "online",
        "application": "NaviSight",
        "version": app.version,
        "detector_ready": detector is not None,
        "device": str(DEVICE),
        "gpu": DEVICE != "cpu",
    }




@app.post("/api/voice/transcribe")
async def transcribe_voice_command(audio: UploadFile = File(...)):
    """Transcribe a short Indonesian voice command recorded by the mobile browser."""
    global whisper_model
    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="Rekaman audio kosong.")
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Ukuran rekaman terlalu besar (maksimal 15 MB).")

    suffix = Path(audio.filename or "voice.webm").suffix
    if not suffix or len(suffix) > 8:
        suffix = ".audio"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        def run_transcription():
            global whisper_model
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from faster_whisper import WhisperModel
            with whisper_model_lock:
                if whisper_model is None:
                    print("[NaviSight] Memuat model Whisper base (CPU/int8)...")
                    whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, info = whisper_model.transcribe(
                temp_path,
                language="id",
                beam_size=1,
                vad_filter=True,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return text

        recognized_text = await run_in_threadpool(run_transcription)
        if not recognized_text:
            raise HTTPException(status_code=422, detail="Suara tidak berhasil dikenali. Coba bicara lebih jelas.")
        return {"status": "success", "text": recognized_text, "language": "id"}
    except HTTPException:
        raise
    except Exception as error:
        print(f"[NaviSight] Voice transcription error: {error}")
        raise HTTPException(
            status_code=500,
            detail="Transkripsi gagal. Pastikan faster-whisper terpasang dan model sudah berhasil dimuat."
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/api/location")
async def receive_location(location: LocationRequest):
    global latest_location

    latest_location = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "accuracy": location.accuracy,
        "updated_at": time.time(),
    }

    return {
        "status": "success",
        "location": latest_location,
    }


@app.get("/api/location")
async def get_location():
    if latest_location is None:
        raise HTTPException(
            status_code=404,
            detail="Lokasi GPS belum tersedia."
        )

    return latest_location


@app.get("/api/search")
async def search_destination(
    q: str,
    latitude: float | None = None,
    longitude: float | None = None,
):
    try:
        if not q or len(q.strip()) < 2:
            raise HTTPException(
                status_code=400,
                detail="Masukkan nama tempat minimal 2 karakter."
            )

        normalized_query = q.lower().strip()

        hospital_keywords = [
            "rumah sakit",
            "hospital",
            "rs terdekat",
        ]

        is_hospital_search = any(
            keyword in normalized_query
            for keyword in hospital_keywords
        )

        # Gunakan GPS dari request atau lokasi terakhir.
        if latest_location is not None:
            if latitude is None:
                latitude = latest_location["latitude"]

            if longitude is None:
                longitude = latest_location["longitude"]

        # Pencarian rumah sakit di sekitar pengguna.
        if is_hospital_search:
            if latitude is None or longitude is None:
                raise HTTPException(
                    status_code=400,
                    detail="Lokasi GPS belum tersedia. Aktifkan GPS terlebih dahulu."
                )

            results = await run_in_threadpool(
                navigation.search_nearby_hospitals,
                latitude,
                longitude,
            )

        # Pencarian nama tempat atau alamat.
        else:
            results = await run_in_threadpool(
                navigation.search_places,
                q,
                latitude,
                longitude,
            )

        return {
            "status": "success",
            "count": len(results),
            "results": results,
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"[NaviSight] Search error: {error}")

        raise HTTPException(
            status_code=502,
            detail=f"Pencarian lokasi gagal: {error}"
        )


@app.post("/api/route")
async def calculate_route(request: RouteRequest):
    try:
        result = await run_in_threadpool(
            navigation.get_walking_route,
            request.start_latitude,
            request.start_longitude,
            request.destination_latitude,
            request.destination_longitude,
        )

        return {
            "status": "success",
            **result,
        }

    except Exception as error:
        print(f"[NaviSight] Route error: {error}")

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


@app.websocket("/ws")
async def camera_stream(websocket: WebSocket):
    await websocket.accept()

    print("[NaviSight] iPhone terhubung ke WebSocket.")

    try:
        while True:
            image_data = await websocket.receive_bytes()

            started_at = time.perf_counter()

            image_array = np.frombuffer(
                image_data,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                await websocket.send_json({
                    "status": "error",
                    "error": "Frame gambar tidak valid.",
                    "objects": [],
                })
                continue

            if detector is None:
                await websocket.send_json({
                    "status": "error",
                    "error": "Model YOLO belum siap.",
                    "objects": [],
                })
                continue

            height, width = frame.shape[:2]

            async with inference_lock:
                detections = await run_in_threadpool(
                    detector.detect,
                    frame
                )

            analyzed = analyzer.analyze(
                detections,
                width
            )

            processing_ms = round(
                (time.perf_counter() - started_at) * 1000,
                2
            )

            objects = [
                {
                    "label": item["label"],
                    "confidence": round(item["confidence"], 3),
                    "position": item["position"],
                    "bbox": list(item["bbox"]),
                }
                for item in analyzed
            ]

            await websocket.send_json({
                "status": "success",
                "objects": objects,
                "object_count": len(objects),
                "processing_ms": processing_ms,
                "frame_width": width,
                "frame_height": height,
                "server_time": time.time(),
            })

    except WebSocketDisconnect:
        print("[NaviSight] iPhone terputus dari WebSocket.")

    except Exception as error:
        print(f"[NaviSight] WebSocket error: {error}")

        try:
            await websocket.close(
                code=1011,
                reason="Internal server error"
            )
        except Exception:
            pass
