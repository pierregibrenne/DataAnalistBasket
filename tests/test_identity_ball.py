import numpy as np
from basket_engine.identity import Identities,jersey_color
from basket_engine.detection import tile_bounds,suppress_balls
def obs(raw,x,color):
    return (raw,np.array([x,0,x+20,50]),np.array(color,dtype=float))
def test_short_gap_relinks():
    t=Identities()
    a=t.update([obs(1,0,[100,100,100])],0)[0][0]
    t.update([], .5)
    b=t.update([obs(2,5,[101,100,100])],1)[0][0]
    assert a==b and t.relinks==1
def test_ambiguous_gap_not_relinked():
    t=Identities()
    old=t.update([obs(1,0,[100,100,100]),obs(2,2,[100,100,100])],0)
    new=t.update([obs(3,1,[100,100,100])],1)
    assert new[0][0] not in {x[0] for x in old}
def test_two_teams_and_unknown():
    t=Identities()
    for i in range(7):
        result=t.update([obs(1,0,[40,125,125]),obs(2,60,[42,125,125]),
                         obs(3,120,[200,125,125]),obs(4,180,[202,125,125])],i)
    assert [team for _,team in result]==[1,1,2,2]
    assert t.team(np.array([120,125,125])) is None
def test_tiling_and_dedup():
    assert tile_bounds(100,100)[-1]==(40,40,100,100)
    rows=[(np.array([0,0,10,10]),.8,1,"sports ball"),(np.array([1,1,11,11]),.3,1,"sports ball"),
          (np.array([80,80,90,90]),.5,1,"sports ball")]
    assert len(suppress_balls(rows))==2
def test_jersey_crop():
    assert jersey_color(np.zeros((100,100,3),dtype=np.uint8),[0,0,50,100]).shape==(3,)
