import pyttsx3
import threading
import queue
import time

from backend.config import VOICE_COOLDOWN


class VoiceAssistant:

    def __init__(self):
        self.messages = queue.Queue()
        self.last_alert = {}
        self.running = True

        self.thread = threading.Thread(
            target=self._speech_worker,
            daemon=True
        )

        self.thread.start()

    def _speech_worker(self):
        engine = pyttsx3.init()

        engine.setProperty("rate", 160)
        engine.setProperty("volume", 1.0)

        while self.running:
            message = self.messages.get()

            if message is None:
                break

            engine.say(message)
            engine.runAndWait()

        engine.stop()

    def announce(self, detections):
        current_time = time.time()

        for detection in detections:
            label = detection["label"]
            position = detection["position"]

            key = f"{label}_{position}"

            last_time = self.last_alert.get(key, 0)

            if current_time - last_time < VOICE_COOLDOWN:
                continue

            message = f"Ada {label} di sebelah {position}"

            self.messages.put(message)

            self.last_alert[key] = current_time

            # Satu peringatan setiap pemanggilan
            break

    def close(self):
        self.running = False
        self.messages.put(None)