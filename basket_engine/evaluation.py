"""Measure event recognition against manually annotated held-out matches."""
from collections import Counter
import json
from pathlib import Path
from .events import ACTIONS

def load_events(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["events"] if isinstance(data, dict) else data

def evaluate(predicted, truth, tolerance_ms=1000, require_player=False):
    if tolerance_ms < 0:
        raise ValueError("Tolerance must be non-negative")
    for e in [*predicted, *truth]:
        if not isinstance(e.get("action"),str) or e["action"] not in ACTIONS or type(e.get("timestamp_ms")) is not int:
            raise ValueError("Each event requires a valid action and integer timestamp_ms")
    # Maximum one-to-one matching of compatible events. No double-counting.
    candidates = []
    for p in predicted:
        compatible = []
        for j,t in enumerate(truth):
            if p["action"] != t["action"]:
                continue
            if require_player and (p.get("player_id") is None or p.get("player_id") != t.get("player_id")):
                continue
            distance = abs(p["timestamp_ms"]-t["timestamp_ms"])
            if distance <= tolerance_ms:
                compatible.append((distance,j))
        candidates.append([j for _,j in sorted(compatible)])
    matched = {}
    def augment(i, visited):
        for j in candidates[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or augment(matched[j], visited):
                matched[j] = i
                return True
        return False
    for i in range(len(predicted)):
        augment(i,set())
    def metrics(tp, fp, fn):
        precision = tp/(tp+fp) if tp+fp else None
        recall = tp/(tp+fn) if tp+fn else None
        f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        return dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=f1)
    count_p=Counter(e["action"] for e in predicted)
    count_t=Counter(e["action"] for e in truth)
    count_m=Counter(truth[j]["action"] for j in matched)
    return {
        "tolerance_ms":tolerance_ms,"require_player":require_player,
        "overall":metrics(len(matched),len(predicted)-len(matched),len(truth)-len(matched)),
        "by_action":{a:metrics(count_m[a],count_p[a]-count_m[a],count_t[a]-count_m[a])
                     for a in sorted(set(count_p)|set(count_t))},
        "matched_pairs":[{"prediction":i,"truth":j} for j,i in sorted(matched.items())]
    }
