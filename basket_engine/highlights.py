"""Export short MP4 clips from the original match, without inventing timestamps."""
import json
import math
import shutil
import subprocess
from pathlib import Path
from .events import ACTIONS

HIGHLIGHTS = {"made_shot", "offensive_rebound", "defensive_rebound", "assist", "steal", "block"}

def plan_highlights(events, duration, before=3.0, after=4.0, include_proposed=False, player=None):
    if not all(math.isfinite(x) for x in (duration,before,after)) or duration <= 0 or before < 0 or after <= 0:
        raise ValueError("Invalid video duration or clip margins")
    result, seen = [], set()
    for event in sorted(events,key=lambda e:e["timestamp_ms"]):
        action=event.get("action")
        if action not in HIGHLIGHTS or event.get("review_status")=="rejected":
            continue
        if event.get("confirmed") is not True:
            if not include_proposed or event.get("possible_duplicate_of"):
                continue
        if player is not None and event.get("player_id") != player:
            continue
        ts=event["timestamp_ms"]
        if type(ts) is not int or not 0 <= ts/1000 < duration:
            continue
        key=event["event_id"]
        if key in seen:
            continue
        seen.add(key)
        start=max(0,ts/1000-before)
        end=min(duration,ts/1000+after)
        result.append({"event_id":key,"action":action,"player_id":event.get("player_id"),
                       "timestamp_ms":ts,"start_seconds":start,"end_seconds":end,
                       "confirmed":event.get("confirmed") is True})
    return result

def export_highlights(video, events_path, output, before=3, after=4, include_proposed=False, player=None):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and ffprobe are required (macOS: brew install ffmpeg)")
    video=Path(video).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    out=Path(output)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new or empty highlights directory")
    probe=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration",
                          "-of","json",str(video)],check=True,capture_output=True,text=True)
    duration=float(json.loads(probe.stdout)["format"]["duration"])
    data=json.loads(Path(events_path).read_text(encoding="utf-8"))
    plan=plan_highlights(data["events"] if isinstance(data,dict) else data,
                         duration,before,after,include_proposed,player)
    out.mkdir(parents=True,exist_ok=True)
    for i,clip in enumerate(plan,1):
        name=f"{i:04d}_{clip['action']}.mp4"
        subprocess.run(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-n",
                        "-ss",f"{clip['start_seconds']:.3f}","-i",str(video),
                        "-t",f"{clip['end_seconds']-clip['start_seconds']:.3f}",
                        "-map","0:v:0","-map","0:a:0?","-vf","scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",
                        "-movflags","+faststart",str(out/name)],check=True)
        clip["file"]=name
    manifest={"status":"provisional" if include_proposed else "reviewed_events_only",
              "clips":plan}
    (out/"highlights.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest
