"""RF-DETR adapter for generic or trusted locally fine-tuned checkpoints."""
from pathlib import Path
from PIL import Image

ALIASES = {"person":"person","player":"person","basketball player":"person",
           "sports ball":"sports ball","basketball":"sports ball","ball":"sports ball",
           "hoop":"hoop","basketball hoop":"hoop","rim":"hoop","referee":"referee"}

class RFDetector:
    def __init__(self, size="nano", threshold=0.35, device="auto", weights=None):
        import torch
        from rfdetr import RFDETRNano, RFDETRSmall
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device
        self.threshold = threshold
        self.custom = weights is not None
        options = {"device":device}
        if self.custom:
            if not Path(weights).is_file():
                raise FileNotFoundError(weights)
            options["pretrain_weights"] = str(weights)
        self.model = {"nano":RFDETRNano,"small":RFDETRSmall}[size](**options)

    def predict(self, rgb):
        import numpy as np
        from rfdetr.util.coco_classes import COCO_CLASSES
        detections = self.model.predict(Image.fromarray(rgb), threshold=self.threshold)
        if not len(detections):
            return detections, []
        names = detections.data.get("class_name")
        if names is None:
            mapping = self.model.class_names if self.custom else COCO_CLASSES
            if not mapping:
                raise ValueError("Checkpoint does not contain class names")
            names = [mapping.get(int(i),"unknown") if isinstance(mapping,dict)
                     else mapping[int(i)] for i in detections.class_id]
        labels = [ALIASES.get(str(n).lower().strip(),"unknown") for n in names]
        keep = [i for i,label in enumerate(labels) if label != "unknown"]
        return detections[np.asarray(keep,dtype=int)], [labels[i] for i in keep]
