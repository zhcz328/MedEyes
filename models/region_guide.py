"""A crop-backed region provider for GRN. This is not a pretrained MedPLIB detector."""

from PIL import ImageStat


class RegionGuide:
    def __init__(self, boxes, confidence, answer_fn=None):
        self.boxes = list(boxes)
        self.confidence = [float(c) for c in confidence]
        if len(self.boxes) != len(self.confidence) or not all(
            0 <= c <= 1 for c in self.confidence
        ):
            raise ValueError("Each candidate box requires a confidence between 0 and 1")
        self.answer_fn = answer_fn

    def detect_regions(self, image, prompt, max_regions):
        return {
            "regions": [
                dict(bbox=b, confidence=c)
                for b, c in zip(self.boxes[:max_regions], self.confidence)
            ]
        }

    def analyze_region(self, image, bbox, prompt):
        crop = image.crop(bbox)
        return dict(
            confidence=self.confidence[self.boxes.index(bbox)],
            analysis={
                "size": list(crop.size),
                "gray_mean": ImageStat.Stat(crop.convert("L")).mean[0],
            },
        )

    def generate_answer(self, **state):
        if self.answer_fn is not None:
            return self.answer_fn(**state)
        # A region provider alone cannot diagnose an image. The RL path decodes with Qwen.
        return "Region selected; diagnostic answer not generated"
