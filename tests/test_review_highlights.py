import json
from basket_engine.review import build_review_page, load_review
from basket_engine.highlights import plan_highlights
from basket_engine.report import build_report

def ev(id,ts,confirmed=False,**kw):
    return dict(event_id=id,timestamp_ms=ts,player_id=7,action="made_shot",points=2,confirmed=confirmed,**kw)

def test_review_offline_and_escaped(tmp_path):
    p=tmp_path/"events.json"
    p.write_text(json.dumps({"events":[ev("a",1000)],"model":"</script><script>bad()</script>"}))
    v=tmp_path/"match clip.mp4"
    v.touch()
    html=build_review_page(p,v,tmp_path/"review.html").read_text()
    assert "match%20clip.mp4" in html
    assert "</script><script>bad()" not in html
    assert '"review_status": "pending"' in html

def test_rejected_never_counted(tmp_path):
    p=tmp_path/"events.json"
    p.write_text(json.dumps({"events":[ev("a",1000,review_status="rejected")]}))
    assert build_report(p,None,tmp_path/"report",include_proposed=True)["statistics"]=={}

def test_highlight_clamp_and_rejections():
    events=[ev("a",500,True),ev("b",4000,review_status="rejected"),
            ev("c",9500,True),ev("d",3000,possible_duplicate_of="a")]
    clips=plan_highlights(events,10,3,4,True)
    assert [c["event_id"] for c in clips]==["a","c"]
    assert clips[0]["start_seconds"]==0 and clips[1]["end_seconds"]==10

def test_review_windows(tmp_path):
    p=tmp_path/"events.json"
    p.write_text(json.dumps({"events":[ev("a",1000,True)]}))
    raw=tmp_path/"raw.jsonl"
    raw.write_text(json.dumps({"window":0,"timestamps_ms":[0,500,1000]})+"\n")
    data=load_review(p,raw)
    assert data["events"][0]["review_status"]=="confirmed"
    assert data["review_windows"]==[{"window":0,"start_ms":0,"end_ms":1000}]
