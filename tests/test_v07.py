import numpy as np
from basket_engine.ball import BallTracker
from basket_engine.region import CourtRegion
from basket_engine.identity import Identities

def box(x,y=100):
    return np.array([x,y,x+10,y+10],float)

def test_ball_unique_and_no_invention():
    t=BallTracker()
    assert t.update([(box(100),.8),(box(500),.4)],0,640,360)[0][0]==100
    assert t.update([(box(105),.23),(box(500),.99)],.04,640,360)[0][0]==105
    assert t.update([], .08,640,360) is None
    assert t.update([(box(500),.2)],1,640,360) is None

def test_ball_ambiguous_acquisition():
    t=BallTracker()
    assert t.update([(box(100),.41),(box(400),.40)],0,640,360) is None

def test_polygon_foot_and_interpolation():
    a=[[.1,.2],[.9,.2],[.9,.9],[.1,.9]]
    b=[[.2,.3],[.9,.3],[.9,.9],[.2,.9]]
    r=CourtRegion([{"timestamp_ms":0,"points":a},{"timestamp_ms":1000,"points":b}])
    p=r.polygon(500,100,100)
    assert np.allclose(p[0],[15,25])
    assert r.accepts([20,0,40,50],p)
    assert not r.accepts([20,0,40,10],p)

def test_team_stays_locked_on_uncertain_crop():
    t=Identities()
    t.anchors=np.array([[40,125,125],[200,125,125]],float)
    for i in range(4):
        result=t.update([(1,box(100),np.array([40,125,125],float))],i*.04)
    assert result[0][1]==1
    for i in range(4,30):
        result=t.update([(1,box(100),np.array([200,125,125],float))],i*.04)
    assert result[0][1]==1
