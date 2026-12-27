import cv2

from backend.camera import CameraController
from backend.services.detector import ObjectDetector
from backend.services.scene_analyzer import SceneAnalyzer
from backend.services.voice_assistant import VoiceAssistant

from backend.config import WINDOW_NAME


def draw_detections(frame, detections):
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]

        label = item["label"]
        confidence = item["confidence"]
        position = item["position"]

        text = (
            f"{label} {confidence:.2f} "
            f"- {position}"
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    return frame


def main():
    camera = None
    voice = None

    try:
        print("=" * 45)
        print("       NAVISIGHT SMART VISUAL ASSISTANT")
        print("=" * 45)

        detector = ObjectDetector()
        analyzer = SceneAnalyzer()
        voice = VoiceAssistant()

        camera = CameraController()

        print("[NaviSight] Sistem berhasil dijalankan.")
        print("[NaviSight] Tekan Q untuk keluar.")

        while True:
            success, frame = camera.read()

            if not success:
                print("[ERROR] Gagal membaca kamera.")
                break

            frame_height, frame_width = frame.shape[:2]

            detections = detector.detect(frame)

            analyzed_objects = analyzer.analyze(
                detections,
                frame_width
            )

            voice.announce(analyzed_objects)

            frame = draw_detections(
                frame,
                analyzed_objects
            )

            # Garis pembagi area kamera
            left_line = int(frame_width * 0.35)
            right_line = int(frame_width * 0.65)

            cv2.line(
                frame,
                (left_line, 0),
                (left_line, frame_height),
                (255, 255, 0),
                1
            )

            cv2.line(
                frame,
                (right_line, 0),
                (right_line, frame_height),
                (255, 255, 0),
                1
            )

            cv2.putText(
                frame,
                f"Objects detected: {len(analyzed_objects)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[NaviSight] Sistem dihentikan.")

    except Exception as error:
        print(f"[ERROR] {error}")

    finally:
        if camera:
            camera.release()

        if voice:
            voice.close()

        cv2.destroyAllWindows()

        print("[NaviSight] Kamera dan sistem ditutup.")


if __name__ == "__main__":
    main()