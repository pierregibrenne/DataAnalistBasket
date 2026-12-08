from basket_engine.core import Detection, player_stats

def test_detection():
    d = Detection(0, 0, "person", (1, 2, 3, 4), .9, 7)
    assert d.to_dict()["track_id"] == 7

def test_unknown_not_counted():
    assert player_stats([{"confirmed": False, "player_id": 7}]) == {}

def test_deduplicate():
    e = dict(event_id="a", confirmed=True, player_id=7, action="made_shot", points=3)
    s = player_stats([e, e])["7"]
    assert s["points"] == 3 and s["shots_attempted"] == 1

def test_miss():
    e = dict(event_id="a", confirmed=True, player_id=7, action="missed_shot")
    assert player_stats([e])["7"]["field_goal_percentage"] == 0
