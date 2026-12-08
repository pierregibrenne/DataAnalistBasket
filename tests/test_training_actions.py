import json
import pytest
from training.prepare_actions import window_target
from training.train_actions import validate

def e(**kw):
    return dict(timestamp_ms=500,player_id=7,action="made_shot",shot_type="two",confirmed=True,review_status="confirmed")|kw

def test_reviewed_target_and_negatives():
    assert window_target([e()], [0,500,1000], [{7}]*3,250)=={"events":[{"frame":1,"player_id":7,"action":"made_shot","shot_type":"two"}]}
    assert window_target([e(review_status="rejected")],[0,500,1000],[{7}]*3,250)=={"events":[]}

def test_pending_or_unseen_actor():
    with pytest.raises(ValueError):
        window_target([e(review_status="pending")],[0,500,1000],[{7}]*3,250)
    with pytest.raises(ValueError):
        window_target([e()],[0,500,1000],[set()]*3,250)

def test_split_leakage(tmp_path):
    (tmp_path/"a.png").touch()
    row=dict(match_id="match-a",images=["a.png"],timestamps_ms=[0],visible_ids=[[]],answer={"events":[]})
    for s in ("train","valid","test"):
        (tmp_path/(s+".jsonl")).write_text(json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="multiple splits"):
        validate(tmp_path)
    row["match_id"]="match-b"
    (tmp_path/"valid.jsonl").write_text(json.dumps(row)+"\n")
    (tmp_path/"test.jsonl").write_text("")
    assert len(validate(tmp_path)["train"])==1
