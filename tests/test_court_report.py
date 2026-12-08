import json
import pytest
from basket_engine.court import Court
from basket_engine.report import build_report

def test_projection():
    c = Court([[0,0],[100,0],[100,100],[0,100]],[[0,0],[28,0],[28,15],[0,15]])
    assert c.project(50,50) == pytest.approx([14,7.5])
    assert c.project(200,200) is None

def test_proposals_excluded_by_default(tmp_path):
    p = tmp_path/"events.json"
    p.write_text(json.dumps({"events":[dict(event_id="a",timestamp_ms=0,player_id=2,
                   action="made_shot",points=2,shot_type="two",confirmed=False)]}))
    report=build_report(p,None,tmp_path/"report")
    assert report["statistics"] == {}
    report=build_report(p,None,tmp_path/"report",include_proposed=True)
    assert report["statistics"]["2"]["points"] == 2
