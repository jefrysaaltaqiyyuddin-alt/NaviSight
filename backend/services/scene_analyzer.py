class SceneAnalyzer:
    @staticmethod
    def get_position(bbox, frame_width):
        x1, _, x2, _ = bbox
        center_x = (x1 + x2) / 2
        relative_position = center_x / max(frame_width, 1)
        if relative_position < 0.35:
            return "kiri"
        if relative_position > 0.65:
            return "kanan"
        return "depan"

    def analyze(self, detections, frame_width):
        return [
            {**item, "position": self.get_position(item["bbox"], frame_width)}
            for item in detections
        ]
