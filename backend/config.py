from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.onnx"

# Local desktop camera defaults. The mobile web client uses the phone camera.
CAMERA_INDEX = 0
WINDOW_NAME = "NaviSight - Smart Visual Assistant"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 320
MAX_DETECTIONS = 8
DEVICE = 0 if torch.cuda.is_available() else "cpu"
VOICE_COOLDOWN = 5
