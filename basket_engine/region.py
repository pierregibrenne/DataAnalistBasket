"""Manually marked, normalized playable-area polygons. No automatic calibration claim."""
import json
from pathlib import Path
import numpy as np

class CourtRegion:
    def __init__(self,keyframes):
        if not keyframes:
            raise ValueError("At least one court keyframe is required")
        self.frames=[]
        for row in keyframes:
            t=float(row["timestamp_ms"])
            p=np.asarray(row["points"],dtype=float)
            if not np.isfinite(t) or t<0 or p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
                raise ValueError("Court points must be normalized x/y pairs in [0,1]")
            if abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))<1e-6:
                raise ValueError("Degenerate court polygon")
            self.frames.append((t,p))
        self.frames.sort(key=lambda x:x[0])
        if len({t for t,_ in self.frames})!=len(self.frames):
            raise ValueError("Duplicate court timestamps")
        if len({len(p) for _,p in self.frames})!=1:
            raise ValueError("Every keyframe must have the same ordered vertices")

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["keyframes"])

    def polygon(self,t,w,h):
        for i,(end,b) in enumerate(self.frames):
            if t<=end:
                if i==0:
                    p=b
                else:
                    start,a=self.frames[i-1]
                    f=(t-start)/(end-start)
                    p=a*(1-f)+b*f
                return (p*[w,h]).astype(np.float32)
        return (self.frames[-1][1]*[w,h]).astype(np.float32)

    @staticmethod
    def accepts(box,polygon,margin=0):
        import cv2
        x1,_,x2,y2=box
        return cv2.pointPolygonTest(polygon,(float((x1+x2)/2),float(y2)),True)>=-margin
