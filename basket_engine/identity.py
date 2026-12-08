"""Conservative short-gap identity stitching and two-team jersey color clustering."""
from dataclasses import dataclass
import numpy as np

def jersey_color(frame, box):
    import cv2
    h,w=frame.shape[:2]
    x1,y1,x2,y2=map(float,box)
    dx,dy=x2-x1,y2-y1
    a,b=max(0,int(x1+.25*dx)),min(w,int(x2-.25*dx))
    c,d=max(0,int(y1+.20*dy)),min(h,int(y1+.52*dy))
    if b-a<4 or d-c<4:
        return None
    lab=cv2.cvtColor(frame[c:d,a:b],cv2.COLOR_BGR2LAB)
    return np.median(lab.reshape(-1,3),axis=0).astype(float)

def center(box):
    return np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])

@dataclass
class State:
    raw:int
    box:np.ndarray
    color:object
    time:float
    observations:int=1
    velocity:object=None

class Identities:
    def __init__(self,max_gap=2.0):
        self.max_gap=max_gap
        self.states={}
        self.raw_to_id={}
        self.next_id=1
        self.relinks=0
        self.anchors=None
        self.team_votes={}
        self.locked_teams={}

    def update(self,observations,timestamp):
        """One-to-one links. Ambiguous new IDs remain separate rather than forced."""
        active={raw for raw,_,_ in observations}
        used={self.raw_to_id[r] for r in active if r in self.raw_to_id}
        choices={}
        for raw,box,color in observations:
            if raw in self.raw_to_id or color is None:
                continue
            candidates=[]
            for pid,state in self.states.items():
                gap=timestamp-state.time
                if pid in used or state.raw in active or state.color is None or not 0<gap<=self.max_gap:
                    continue
                height=max(1,state.box[3]-state.box[1])
                predicted=center(state.box)+(state.velocity*min(gap,.35) if state.velocity is not None else 0)
                displacement=np.linalg.norm(center(box)-predicted)/height
                known=self.locked_teams.get(pid)
                observed=self.team(color)
                if known is not None and observed is not None and known!=observed:
                    continue
                difference=np.linalg.norm(color-state.color)
                if displacement<=min(2.0,.6+gap) and difference<=24:
                    candidates.append((displacement+difference/24,pid))
            choices[raw]=sorted(candidates)
        output=[]
        for raw,box,color in observations:
            pid=self.raw_to_id.get(raw)
            if pid is None:
                c=choices.get(raw,[])
                if c and (len(c)==1 or c[1][0]-c[0][0]>.35):
                    target=c[0][1]
                    competing=[v[0][0] for k,v in choices.items() if k!=raw and v and v[0][1]==target]
                    if target not in used and all(x-c[0][0]>.35 for x in competing):
                        pid=target
                        self.raw_to_id.pop(self.states[pid].raw,None)
                        self.relinks+=1
                if pid is None:
                    pid=self.next_id
                    self.next_id+=1
                self.raw_to_id[raw]=pid
            used.add(pid)
            old=self.states.get(pid)
            if old and color is not None and old.color is not None:
                color=.8*old.color+.2*color
            elif old and color is None:
                color=old.color
            velocity=np.zeros(2)
            if old and timestamp>old.time:
                instant=(center(box)-center(old.box))/(timestamp-old.time)
                velocity=.5*instant+.5*(old.velocity if old.velocity is not None else instant)
            self.states[pid]=State(raw,np.asarray(box),color,timestamp,1 if old is None else old.observations+1,velocity)
            output.append(pid)
        self.fit_teams(output)
        results=[]
        for pid in output:
            if pid not in self.locked_teams:
                observed=self.team(self.states[pid].color)
                votes=self.team_votes.setdefault(pid,[0,0])
                if observed is not None:
                    votes[observed-1]+=1
                winner=int(np.argmax(votes))
                if votes[winner]>=4 and votes[winner]-votes[1-winner]>=3:
                    self.locked_teams[pid]=winner+1
            # No team switching within a provisional identity; uncertain stays unknown.
            results.append((pid,self.locked_teams.get(pid)))
        return results

    def fit_teams(self,active):
        if self.anchors is not None:
            return
        colors=np.array([self.states[p].color for p in active
                         if self.states[p].observations>=4 and self.states[p].color is not None])
        if len(colors)<4:
            return
        distances=np.linalg.norm(colors[:,None]-colors[None,:],axis=2)
        i,j=np.unravel_index(distances.argmax(),distances.shape)
        anchors=colors[[i,j]].copy()
        for _ in range(10):
            groups=np.argmin(np.linalg.norm(colors[:,None]-anchors[None,:],axis=2),axis=1)
            if min(np.bincount(groups,minlength=2))<2:
                return
            anchors=np.array([np.median(colors[groups==k],axis=0) for k in (0,1)])
        separation=np.linalg.norm(anchors[0]-anchors[1])
        residual=np.linalg.norm(colors-anchors[groups],axis=1)
        if separation>=35 and np.median(residual)<separation*.25:
            self.anchors=anchors[np.argsort(anchors[:,0])]

    def team(self,color):
        if self.anchors is None or color is None:
            return None
        dist=np.linalg.norm(self.anchors-color,axis=1)
        order=np.argsort(dist)
        return int(order[0])+1 if dist[order[0]]<=30 and dist[order[1]]-dist[order[0]]>=12 else None
