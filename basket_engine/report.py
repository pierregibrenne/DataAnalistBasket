"""Deterministic reports, shot maps and position-density maps."""
import json
from pathlib import Path
from collections import defaultdict
from bisect import bisect_left
from .core import player_stats
from .court import Court, project_tracks
from .events import ACTIONS

def build_report(events_path, detections_path, output, calibration=None, include_proposed=False):
    data = json.loads(Path(events_path).read_text(encoding="utf-8"))
    events = data["events"] if isinstance(data, dict) else data
    valid = []
    seen = set()
    for e in events:
        if e.get("review_status") == "rejected":
            continue
        if not isinstance(e.get("action"), str) or e["action"] not in ACTIONS or type(e.get("player_id")) is not int:
            continue
        if e.get("confirmed") is not True and (not include_proposed or e.get("possible_duplicate_of")):
            continue
        if e["event_id"] in seen:
            continue
        seen.add(e["event_id"])
        valid.append({**e, "confirmed": True})
    stats = player_stats(valid)
    positions = defaultdict(list)
    court = Court.load(calibration) if calibration else None
    if court:
        for p in project_tracks(detections_path, court):
            positions[p["player_id"]].append(p)
        for sequence in positions.values():
            sequence.sort(key=lambda p: p["timestamp_ms"])
    shots = defaultdict(list)
    for e in valid:
        if e["action"] not in ("made_shot", "missed_shot"):
            continue
        player = e["player_id"]
        points = positions[player]
        timestamps = [p["timestamp_ms"] for p in points]
        j = bisect_left(timestamps, e["timestamp_ms"])
        nearby = points[max(0,j-1):j+1]
        nearest = min(nearby, key=lambda p: abs(p["timestamp_ms"]-e["timestamp_ms"])) if nearby else None
        xy = nearest["xy"] if nearest and abs(nearest["timestamp_ms"]-e["timestamp_ms"]) <= 250 else None
        shots[str(player)].append({"timestamp_ms": e["timestamp_ms"], "made": e["action"]=="made_shot", "xy": xy})
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    report = {"status": "provisional_includes_ai_proposals" if include_proposed else "reviewed_events_only",
              "statistics": stats, "shot_locations": shots, "events_used": len(valid),
              "calibrated": bool(court), "unresolved_events": len(events)-len(valid)}
    (out/"statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if court:
        (out/"positions.jsonl").write_text("".join(json.dumps(p)+"\n" for seq in positions.values() for p in seq), encoding="utf-8")
        render_maps(out, court, positions, shots)
    return report

def render_maps(out, court, positions, shots):
    import cv2
    import numpy as np
    # Uniform scale preserves the aspect ratio of the actual court.
    scale = 30
    w, h = round(court.length*scale)+1, round(court.width*scale)+1
    def base():
        img = np.full((h,w,3), (185, 218, 237), dtype=np.uint8)
        cv2.rectangle(img,(0,0),(w-1,h-1),(80,80,80),2)
        cv2.line(img,(w//2,0),(w//2,h-1),(80,80,80),2)
        cv2.circle(img,(w//2,h//2),round(1.8*scale),(80,80,80),2)
        return img
    def pixel(xy):
        return tuple(round(v*scale) for v in xy)
    for player in set(map(str, positions)) | set(shots):
        image = base()
        density = np.zeros((h,w), dtype=np.float32)
        for p in positions.get(int(player), []):
            x,y = pixel(p["xy"])
            density[y,x] += 1
        if density.max() > 0:
            density = cv2.GaussianBlur(density,(0,0),sigmaX=15)
            heat = cv2.applyColorMap(np.uint8(density/density.max()*255),cv2.COLORMAP_TURBO)
            alpha = np.clip(density/density.max(),0,.8)[:,:,None]
            img = np.uint8(image*(1-alpha)+heat*alpha)
            cv2.imwrite(str(out/f"player_{int(player)}_movement_heatmap.png"),img)
        for shot in shots.get(player,[]):
            if shot["xy"] is None:
                continue
            x,y = pixel(shot["xy"])
            if shot["made"]:
                cv2.circle(image,(x,y),5,(30,150,20),-1)
            else:
                cv2.drawMarker(image,(x,y),(20,20,220),cv2.MARKER_TILTED_CROSS,12,2)
        cv2.imwrite(str(out/f"player_{int(player)}_shots.png"),image)
