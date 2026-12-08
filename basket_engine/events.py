"""Normalize model proposals. Never treat a prediction as reviewed ground truth."""
import json
import re
from collections import defaultdict

ACTIONS = {"made_shot", "missed_shot", "offensive_rebound", "defensive_rebound",
           "assist", "steal", "block", "turnover"}

def parse_proposals(text, times, visible_ids, window_id):
    """Frame indices are zero-based, relative to the images shown to the model."""
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if match:
        text = match.group(1)
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("events"), list):
        raise ValueError("Expected a JSON object with an events array")
    result = []
    for i, item in enumerate(obj["events"]):
        if not isinstance(item, dict):
            continue
        action, frame = item.get("action"), item.get("frame")
        if not isinstance(action, str) or action not in ACTIONS or type(frame) is not int or not 0 <= frame < len(times):
            continue
        track = item.get("player_id")
        if type(track) is not int or track not in visible_ids[frame]:
            track = None
        kind = item.get("shot_type")
        if kind not in ("free_throw", "two", "three"):
            kind = None
        if action not in ("made_shot", "missed_shot"):
            kind = None
        points = {"free_throw": 1, "two": 2, "three": 3}.get(kind) if action == "made_shot" else None
        result.append(dict(event_id=f"{window_id}-{i}", timestamp_ms=times[frame],
                           player_id=track, action=action, shot_type=kind, points=points,
                           confirmed=False, source="qwen_vl", evidence_frame=frame))
    return result

def flag_duplicates(events, tolerance_ms=1200):
    """Flag close same-player events for review, never silently delete genuine actions."""
    previous = defaultdict(list)
    for event in sorted(events, key=lambda x: x["timestamp_ms"]):
        player = event.get("player_id")
        if player is None:
            continue
        action = event["action"]
        family = "shot" if action in ("made_shot", "missed_shot") else action
        key = (player, family)
        recent = previous[key]
        previous[key] = [e for e in recent if event["timestamp_ms"] - e["timestamp_ms"] <= tolerance_ms]
        if previous[key]:
            event["possible_duplicate_of"] = previous[key][-1]["event_id"]
        previous[key].append(event)
    return events
