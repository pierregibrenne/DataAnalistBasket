from basket_engine.evaluation import evaluate

def event(ts, player=7, action="made_shot"):
    return dict(timestamp_ms=ts,player_id=player,action=action)

def test_duplicate_is_false_positive():
    r=evaluate([event(950),event(1050)],[event(1000)])
    assert r["overall"]["tp"]==1 and r["overall"]["fp"]==1

def test_missing_event():
    r=evaluate([], [event(1000)])
    assert r["overall"]["fn"]==1 and r["overall"]["recall"]==0

def test_matching_player():
    assert evaluate([event(1000,5)],[event(1000,7)],require_player=True)["overall"]["tp"]==0

def test_maximum_matching():
    r=evaluate([event(1000),event(0)],[event(500),event(1500)],600)
    assert r["overall"]["tp"]==2
