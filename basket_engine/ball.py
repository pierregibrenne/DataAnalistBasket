"""Select at most one observed ball; never fabricate a detection during an occlusion."""
import numpy as np

def center(box):
    return (np.asarray(box[:2])+np.asarray(box[2:]))/2

class BallTracker:
    def __init__(self,acquire=.30,max_gap=.40):
        self.acquire=acquire
        self.max_gap=max_gap
        self.last=None
        self.velocity=np.zeros(2)

    def update(self,candidates,t,width,height):
        """Candidates are (bbox, detector confidence). Return candidate or None."""
        diag=float(np.hypot(width,height))
        if self.last is not None and t-self.last[2]>self.max_gap:
            self.last=None
            self.velocity[:]=0
        scored=[]
        for box,conf in candidates:
            box=np.asarray(box,dtype=float)
            w,h=box[2:]-box[:2]
            if not np.isfinite(box).all() or not np.isfinite(conf) or w<2 or h<2 or max(w,h)>diag*.10 or not .42<=w/h<=2.4:
                continue
            c=center(box)
            if self.last is None:
                if conf<self.acquire:
                    continue
                rank=float(conf)
            else:
                prev,old_conf,when=self.last
                dt=max(.001,t-when)
                predicted=center(prev)+self.velocity*dt
                gate=diag*min(.20,.035+dt*.65)
                dist=np.linalg.norm(c-predicted)
                ratio=max(w/(prev[2]-prev[0]),(prev[2]-prev[0])/w,
                          h/(prev[3]-prev[1]),(prev[3]-prev[1])/h)
                if dist>gate or ratio>3:
                    continue
                rank=float(conf)-.40*dist/gate-.08*abs(np.log(ratio))
            scored.append((rank,box,float(conf)))
        scored.sort(key=lambda r:r[0],reverse=True)
        if not scored:
            return None
        rank,box,conf=scored[0]
        if len(scored)>1:
            second=scored[1]
            if rank-second[0]<.07 and np.linalg.norm(center(box)-center(second[1]))>max(box[2]-box[0],box[3]-box[1])*1.5:
                return None
        if self.last is not None:
            prev,_,when=self.last
            dt=max(.001,t-when)
            velocity=(center(box)-center(prev))/dt
            self.velocity=.5*self.velocity+.5*velocity
        self.last=(box,conf,t)
        return box,conf
