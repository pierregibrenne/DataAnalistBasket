"""RF-DETR adapter. Generic COCO weights detect people and sports balls, not hoops."""
from PIL import Image

class RFDetector:
    def __init__(self, size="nano", threshold=0.35, device="auto"):
        import torch
        from rfdetr import RFDETRNano, RFDETRSmall
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device
        self.threshold = threshold
        self.model = {"nano": RFDETRNano, "small": RFDETRSmall}[size](device=device)

    def predict(self, rgb):
        from rfdetr.util.coco_classes import COCO_CLASSES
        detections = self.model.predict(Image.fromarray(rgb), threshold=self.threshold)
        labels = [COCO_CLASSES.get(int(i), "unknown") if isinstance(COCO_CLASSES, dict)
                  else COCO_CLASSES[int(i)] for i in detections.class_id]
        keep = [i for i, label in enumerate(labels) if label in ("person", "sports ball")]
        import numpy as np
        return detections[np.asarray(keep, dtype=int)], [labels[i] for i in keep]
