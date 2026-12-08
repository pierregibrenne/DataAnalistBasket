"""Pure functions for output validation and event aggregation."""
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

    def to_dict(self):
        return asdict(self)

def player_stats(events):
    """Only confirmed, attributed events count. A shot outcome is one event."""
    stats = {}
    seen = set()
    for event in events:
        if not event.get("confirmed") or event.get("player_id") is None:
            continue
        key = event["event_id"]
        if key in seen:
            continue
        seen.add(key)
        p = str(event["player_id"])
        s = stats.setdefault(p, dict(points=0, shots_attempted=0, shots_made=0,
            rebounds=0, assists=0, steals=0, blocks=0, turnovers=0))
        action = event["action"]
        if action in ("made_shot", "missed_shot"):
            s["shots_attempted"] += 1
            if action == "made_shot":
                s["shots_made"] += 1
                points = event.get("points")
                if points in (1, 2, 3):
                    s["points"] += points
        elif action in ("offensive_rebound", "defensive_rebound"):
            s["rebounds"] += 1
        elif action in ("assist", "steal", "block", "turnover"):
            s[{"assist":"assists","steal":"steals","block":"blocks","turnover":"turnovers"}[action]] += 1
    for s in stats.values():
        n = s["shots_attempted"]
        s["field_goal_percentage"] = 100 * s["shots_made"] / n if n else None
    return stats
