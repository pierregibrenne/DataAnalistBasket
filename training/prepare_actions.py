"""Export reviewed windows as multi-image Qwen training samples."""
import argparse
import bisect
import json
from pathlib import Path
from basket_engine.events import ACTIONS
from basket_engine.recognition import read_tracks

def window_target(events, times, visible_ids, tolerance_ms):
    if not times or len(times)!=len(visible_ids):
        raise ValueError("Invalid sampled frames")
    if times != sorted(set(times)):
        raise ValueError("Frame times must be strictly increasing")
    target=[]
    for e in events:
        ts=e["timestamp_ms"]
        if not times[0]<=ts<=times[-1]:
            continue
        if e.get("review_status")=="rejected":
            continue
        if e.get("review_status")!="confirmed" or e.get("confirmed") is not True:
            raise ValueError("Window contains an unresolved event")
        if e.get("action") not in ACTIONS:
            raise ValueError("Unknown reviewed action")
        i=min(range(len(times)),key=lambda j:abs(times[j]-ts))
        if abs(times[i]-ts)>tolerance_ms:
            raise ValueError("Action is too far from a sampled frame")
        player=e.get("player_id")
        if player is not None and (type(player) is not int or player not in visible_ids[i]):
            raise ValueError("Reviewed actor is not visible at the closest sampled frame; correct the event or leave actor unknown")
        kind=e.get("shot_type")
        if kind not in (None,"two","three","free_throw"):
            raise ValueError("Invalid shot type")
        if e["action"] not in ("made_shot","missed_shot"):
            kind=None
        target.append({"frame":i,"player_id":player,"action":e["action"],"shot_type":kind})
    target.sort(key=lambda e:e["frame"])
    return {"events":target}

def track_ids(tracks, keys, ts, fps):
    j=bisect.bisect_left(keys,ts)
    candidates=keys[max(0,j-1):j+1]
    nearest=min(candidates,key=lambda k:abs(k-ts)) if candidates else None
    return tracks[nearest] if nearest is not None and abs(nearest-ts)<=max(5,500/fps) else set()

def prepare(manifest, output, tolerance_ms=250):
    import cv2
    from PIL import Image
    manifest=Path(manifest).resolve()
    entries=json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries,list) or not entries or tolerance_ms<0:
        raise ValueError("Expected a non-empty match manifest and non-negative tolerance")
    ids=set()
    videos=set()
    for entry in entries:
        match=entry["match_id"]
        if not isinstance(match,str) or not match or match in ids:
            raise ValueError("Each match needs a unique match_id")
        ids.add(match)
        if entry["split"] not in ("train","valid","test"):
            raise ValueError("Invalid split")
        video=(manifest.parent/entry["video"]).resolve()
        if video in videos:
            raise ValueError("The same video appears multiple times")
        videos.add(video)
    out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty dataset directory")
    out.mkdir(parents=True,exist_ok=True)
    records={s:[] for s in ("train","valid","test")}
    skipped=[]
    for m,entry in enumerate(entries):
        def path(name):
            return (manifest.parent/entry[name]).resolve()
        reviewed=json.loads(path("events").read_text(encoding="utf-8"))
        covered=reviewed.get("reviewed_windows",[])
        if not isinstance(covered,list) or any(type(i) is not int for i in covered):
            raise ValueError("Invalid reviewed window IDs")
        windows=[json.loads(line) for line in path("raw").read_text(encoding="utf-8").splitlines() if line.strip()]
        available={w["window"] for w in windows}
        if not set(covered)<=available or len(available)!=len(windows):
            raise ValueError("Review and raw recognition logs do not match")
        tracks=read_tracks(path("detections"))
        keys=sorted(tracks)
        cap=cv2.VideoCapture(str(path("video")))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open annotated video")
            fps=cap.get(cv2.CAP_PROP_FPS)
            if fps<=0:
                raise ValueError("Invalid frame rate")
            for n,w in enumerate(windows):
                if w["window"] not in covered:
                    continue
                times=w["timestamps_ms"]
                try:
                    visible=[track_ids(tracks,keys,ts,fps) for ts in times]
                    target=window_target(reviewed["events"],times,visible,tolerance_ms)
                except (ValueError,TypeError) as exc:
                    skipped.append({"match_id":entry["match_id"],"window":w["window"],"reason":str(exc)})
                    continue
                folder=out/"frames"/f"match_{m:04d}"/f"window_{n:05d}"
                folder.mkdir(parents=True,exist_ok=True)
                images=[]
                for k,ts in enumerate(times):
                    frame_index=round(ts*fps/1000)
                    cap.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
                    ok,frame=cap.read()
                    if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(frame_index+1))>0.5:
                        raise ValueError("Cannot reconstruct annotated frame; check source video and raw log")
                    image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    image.thumbnail((768,768))
                    dest=folder/f"{k:03d}.png"
                    image.save(dest)
                    images.append(str(dest.relative_to(out)))
                records[entry["split"]].append({"match_id":entry["match_id"],"window":w["window"],
                    "images":images,"timestamps_ms":times,"visible_ids":[sorted(v) for v in visible],"answer":target})
        finally:
            cap.release()
    for split,rows in records.items():
        (out/(split+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    summary={"counts":{k:len(v) for k,v in records.items()},"skipped":skipped}
    (out/"dataset_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--tolerance-ms",type=int,default=250)
    a=p.parse_args()
    print(json.dumps(prepare(a.manifest,a.output,a.tolerance_ms),indent=2))
