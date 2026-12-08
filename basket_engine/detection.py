"""RF-DETR adapter with optional tiled recovery for small basketballs."""
from pathlib import Path
from PIL import Image
import numpy as np
from .runtime import resolve_device

ALIASES = {"person":"person","player":"person","basketball player":"person",
           "sports ball":"sports ball","basketball":"sports ball","ball":"sports ball",
           "hoop":"hoop","basketball hoop":"hoop","rim":"hoop","referee":"referee"}

def tile_bounds(width,height):
    # Overlapping quadrants keep objects near tile boundaries visible.
    return [(x,y,min(width,x+int(width*.6)+1),min(height,y+int(height*.6)+1))
            for y in (0,int(height*.4)) for x in (0,int(width*.4))]

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=x*y
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.

def suppress_balls(rows):
    keep=[]
    for row in sorted(rows,key=lambda x:x[1],reverse=True):
        if all(iou(row[0],other[0])<.4 for other in keep):
            keep.append(row)
    return keep

class RFDetector:
    def __init__(self,size="nano",threshold=.35,device="auto",weights=None,
                 ball_threshold=.15,ball_tiles=False,tile_interval=4):
        from rfdetr import RFDETRNano, RFDETRSmall
        self.device=resolve_device(device)
        self.threshold=threshold
        self.ball_threshold=ball_threshold
        self.ball_tiles=ball_tiles
        self.tile_interval=max(1,int(tile_interval))
        self.frame_index=0
        self.tile_search_frames=0
        options={"device":self.device}
        if weights:
            if not Path(weights).is_file():
                raise FileNotFoundError(weights)
            options["pretrain_weights"]=str(weights)
        self.model={"nano":RFDETRNano,"small":RFDETRSmall}[size](**options)

    def _rows(self,rgb,ball_only=False,offset=(0,0)):
        detections=self.model.predict(Image.fromarray(rgb),threshold=min(self.threshold,self.ball_threshold))
        if not len(detections):
            return []
        names=detections.data.get("class_name")
        if names is None:
            raise RuntimeError("RF-DETR returned no class names; verify supported package version and checkpoint.")
        rows=[]
        for box,score,cls,name in zip(detections.xyxy,detections.confidence,detections.class_id,names):
            label=ALIASES.get(str(name).lower().strip())
            if not label or (ball_only and label!="sports ball"):
                continue
            if score < (self.ball_threshold if label=="sports ball" else self.threshold):
                continue
            x,y=offset
            shifted=np.asarray(box,dtype=float)+[x,y,x,y]
            rows.append((shifted,float(score),int(cls),label))
        return rows

    def predict(self,rgb):
        import supervision as sv
        rows=self._rows(rgb)
        balls=[r for r in rows if r[3]=="sports ball"]
        search=self.ball_tiles and self.frame_index%self.tile_interval==0 and not any(r[1]>=self.threshold for r in balls)
        self.frame_index+=1
        if search:
            self.tile_search_frames+=1
            h,w=rgb.shape[:2]
            for x1,y1,x2,y2 in tile_bounds(w,h):
                balls.extend(self._rows(rgb[y1:y2,x1:x2],True,(x1,y1)))
        rows=[r for r in rows if r[3]!="sports ball"]+suppress_balls(balls)
        if not rows:
            return sv.Detections.empty(),[]
        return sv.Detections(xyxy=np.asarray([r[0] for r in rows],dtype=np.float32),
            confidence=np.asarray([r[1] for r in rows],dtype=np.float32),
            class_id=np.asarray([r[2] for r in rows],dtype=int)),[r[3] for r in rows]
