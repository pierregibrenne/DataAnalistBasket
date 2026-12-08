"""Opt-in real-weight CPU smoke tests; these do not measure basketball accuracy."""
import argparse
import json
from pathlib import Path
import tempfile

def detector_smoke():
    import cv2
    import numpy as np
    from basket_engine.pipeline import analyze
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        video=root/"fixture.mp4"
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),5,(320,240))
        if not writer.isOpened():
            raise RuntimeError("Cannot create execution fixture")
        for i in range(3):
            frame=np.zeros((240,320,3),dtype=np.uint8)
            cv2.circle(frame,(90+i*10,100),12,(0,120,255),-1)
            writer.write(frame)
        writer.release()
        result=analyze(video,root/"out",device="cpu",max_frames=2,ball_tiles=True)
        assert result["frames_processed"]==2
        assert (root/"out"/"annotated.mp4").stat().st_size>0
        print("RF-DETR + ByteTrack real execution:",json.dumps(result))

def qwen_smoke():
    from PIL import Image
    from basket_engine.recognition import QwenRecognizer
    model=QwenRecognizer(device="cpu")
    # Blank frames intentionally: exercise actual processor and generation, not action accuracy.
    response=model.predict([Image.new("RGB",(96,96)),Image.new("RGB",(96,96))],[0,500],[set(),set()],max_new_tokens=64)
    if not isinstance(response,str) or not response.strip():
        raise RuntimeError("Model produced no text")
    print("Qwen3-VL real generation:",response)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("component",choices=["detector","qwen"])
    a=p.parse_args()
    {"detector":detector_smoke,"qwen":qwen_smoke}[a.component]()
