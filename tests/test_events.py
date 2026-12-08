import json
import pytest
from basket_engine.events import parse_proposals, flag_duplicates

def test_valid_player_and_unknown_points():
    data = {"events":[{"frame":0,"player_id":7,"action":"made_shot","shot_type":None}]}
    e = parse_proposals(json.dumps(data), [500], [{7}], "a")[0]
    assert e["player_id"] == 7 and e["points"] is None and not e["confirmed"]

def test_unknown_player_and_bad_frame():
    data = {"events":[{"frame":0,"player_id":99,"action":"steal"},{"frame":2,"player_id":7,"action":"steal"}]}
    e = parse_proposals(json.dumps(data), [0], [{7}], "a")
    assert len(e)==1 and e[0]["player_id"] is None

def test_invalid_response():
    with pytest.raises(ValueError):
        parse_proposals("not json",[0],[{7}],"a")

def test_duplicate_is_flagged_not_removed():
    events = [dict(event_id="a",timestamp_ms=1000,player_id=7,action="made_shot"),
              dict(event_id="b",timestamp_ms=1600,player_id=7,action="missed_shot")]
    assert flag_duplicates(events)[1]["possible_duplicate_of"] == "a"
    assert len(events)==2
