"""Compare operational metrics, not ground-truth accuracy."""
import argparse
import collections
import json
from pathlib import Path

def metrics(root):
    root=Path(root)
    s=json.loads((root/"summary.json").read_text())
    balls=collections.Counter()
    tracks=set()
    raw=set()
    teams=collections.defaultdict(set)
    unknown=observations=0
    with (root/"detections.jsonl").open() as f:
        for line in f:
            d=json.loads(line)
            if d["label"]=="sports ball":
                balls[d["frame"]]+=1
            if d["label"]=="person_track":
                p=d["track_id"]
                tracks.add(p)
                raw.add(d.get("raw_track_id"))
                observations+=1
                if d.get("team_id") is None:
                    unknown+=1
                else:
                    teams[p].add(d["team_id"])
    n=s["frames_processed"]
    elapsed=s["elapsed_seconds"]
    return {"frames":n,"source_fps":s["source_fps"],"stride":s["stride"],
        "elapsed_seconds":elapsed,"processing_fps":round(n/elapsed,2) if elapsed else None,
        "ball_candidates":s.get("ball_candidates",sum(balls.values())),
        "ball_output_frames":len(balls),"multiple_ball_output_frames":sum(v>1 for v in balls.values()),
        "person_track_observations":observations,"unique_ids":len(tracks),"unique_raw_ids":len(raw-{None}),
        "team_switch_ids":sum(len(v)>1 for v in teams.values()),
        "unknown_team_fraction":round(unknown/observations,3) if observations else None,
        "excluded_people":s.get("excluded_people"),"tile_search_frames":s.get("tile_search_frames")}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    a=p.parse_args()
    before,after=metrics(a.before),metrics(a.after)
    comparable=all(before[k]==after[k] for k in ("frames","source_fps","stride"))
    print(json.dumps({"same_sampling":comparable,"before":before,"after":after,
                      "warning":"Use the same source video and frame range. Lower counts do not prove accuracy."},indent=2))
