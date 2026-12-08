"""Pure event aggregation. Only attributed, confirmed events count."""
from dataclasses import dataclass, asdict
from typing import Optional

@dataclass(frozen=True)
class Detection:
    frame: int
    timestamp_ms: int
    label: str
    bbox: tuple[float, float, float, float]
    confidence: float
    track_id: Optional[int] = None
    team_id: Optional[int] = None
    raw_track_id: Optional[int] = None

    def to_dict(self):
        return asdict(self)

def player_stats(events):
    stats = {}
    seen = set()
    for event in events:
        if event.get("confirmed") is not True or event.get("player_id") is None:
            continue
        key = event["event_id"]
        if key in seen:
            continue
        seen.add(key)
        p = str(event["player_id"])
        s = stats.setdefault(p, dict(points=0, shots_attempted=0, shots_made=0,
            field_goals_attempted=0, field_goals_made=0, free_throws_attempted=0, free_throws_made=0,
            three_points_attempted=0, three_points_made=0, unknown_shot_type=0,
            unvalued_made_shots=0, rebounds=0, offensive_rebounds=0, defensive_rebounds=0,
            assists=0, steals=0, blocks=0, turnovers=0))
        action = event["action"]
        if action in ("made_shot", "missed_shot"):
            made = int(action == "made_shot")
            s["shots_attempted"] += 1
            s["shots_made"] += made
            kind = event.get("shot_type")
            if kind is None and made:
                kind = {1:"free_throw",2:"two",3:"three"}.get(event.get("points"))
            if kind == "free_throw":
                s["free_throws_attempted"] += 1
                s["free_throws_made"] += made
            elif kind in ("two", "three"):
                s["field_goals_attempted"] += 1
                s["field_goals_made"] += made
                if kind == "three":
                    s["three_points_attempted"] += 1
                    s["three_points_made"] += made
            else:
                s["unknown_shot_type"] += 1
            if made:
                value = {"free_throw":1,"two":2,"three":3}.get(kind)
                if value is not None:
                    s["points"] += value
                else:
                    s["unvalued_made_shots"] += 1
        elif action in ("offensive_rebound", "defensive_rebound"):
            s["rebounds"] += 1
            s[action+"s"] += 1
        elif action in ("assist", "steal", "block", "turnover"):
            s[{"assist":"assists","steal":"steals","block":"blocks","turnover":"turnovers"}[action]] += 1
    for s in stats.values():
        for prefix, made, attempts in [
            ("shot", "shots_made","shots_attempted"),
            ("field_goal","field_goals_made","field_goals_attempted"),
            ("free_throw","free_throws_made","free_throws_attempted"),
            ("three_point","three_points_made","three_points_attempted")]:
            s[prefix+"_percentage"] = 100*s[made]/s[attempts] if s[attempts] else None
    return stats
