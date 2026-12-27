import cv2

from backend.config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)


class CameraController:

    def __init__(self):
        self.camera = cv2.VideoCapture(CAMERA_INDEX)

        self.camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            FRAME_WIDTH
        )

        self.camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            FRAME_HEIGHT
        )

        if not self.camera.isOpened():
            raise RuntimeError(
                "Kamera tidak dapat dibuka. "
                "Periksa kamera atau CAMERA_INDEX."
            )

    def read(self):
        return self.camera.read()

    def release(self):
        if self.camera:
            self.camera.release()