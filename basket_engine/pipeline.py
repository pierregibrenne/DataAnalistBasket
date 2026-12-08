"""Real inference pipeline: video -> RF-DETR -> ByteTrack -> annotated video + JSONL."""
import json
import time
from pathlib import Path
from .core import Detection

def analyze(video, output, size="nano", threshold=0.35, device="auto", stride=1, max_frames=None, weights=None, ball_threshold=.15, ball_tiles=False, court_region=None, tile_interval=4, ball_acquire=.30):
    import cv2
    import numpy as np
    import supervision as sv
    from .detection import RFDetector
    if tile_interval<1 or not 0<=ball_acquire<=1:
        raise ValueError("Invalid tile interval or ball acquisition threshold")
    if stride < 1 or (max_frames is not None and max_frames < 1):
        raise ValueError("stride and max_frames must be positive")
    if not 0 <= threshold <= 1 or not 0 <= ball_threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video}")
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            raise ValueError("Invalid input frame rate")
        width, height = int(cap.get(3)), int(cap.get(4))
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").unlink(missing_ok=True)
        detector = RFDetector(size, threshold, device, weights, ball_threshold, ball_tiles,tile_interval)
        from .region import CourtRegion
        from .ball import BallTracker
        region=CourtRegion.load(court_region) if court_region else None
        ball_tracker=BallTracker(acquire=ball_acquire)
        excluded_people=ball_candidates=0
        from .identity import Identities, jersey_color
        tracker = sv.ByteTrack(frame_rate=max(1, round(fps / stride)), lost_track_buffer=60)
        identities = Identities()
        ball_frames = 0
        team_counts = {1: set(), 2: set()}
        writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / stride, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video")
        frame_no = -1
        processed = 0
        count = 0
        start = time.perf_counter()
        with (out / "detections.jsonl").open("w", encoding="utf-8") as log, (out / "ball_candidates.jsonl").open("w",encoding="utf-8") as candidate_log:
            while max_frames is None or processed < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                if frame_no % stride:
                    continue
                detections, labels = detector.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ts = round(frame_no * 1000 / fps)
                polygon=region.polygon(ts,width,height) if region else None
                mask=[]
                candidates=[]
                for box,score,label in zip(detections.xyxy,detections.confidence,labels):
                    if label=="sports ball":
                        candidates.append((box,float(score)))
                        candidate_log.write(json.dumps(Detection(frame_no,ts,label,tuple(map(float,box)),float(score)).to_dict())+"\n")
                    accepted=label=="person" and (polygon is None or region.accepts(box,polygon,margin=height*.015))
                    excluded_people+=int(label=="person" and not accepted)
                    mask.append(accepted)
                ball_candidates+=len(candidates)
                selected=ball_tracker.update(candidates,ts/1000,width,height)
                people = detections[np.asarray(mask,dtype=bool)]
                tracked = tracker.update_with_detections(people)
                observations = [(int(raw), box, jersey_color(frame,box)) for box,raw in zip(tracked.xyxy, tracked.tracker_id if tracked.tracker_id is not None else [])]
                assignments = identities.update(observations,ts/1000)
                ball_frames += int(selected is not None)
                for box, score, label in zip(detections.xyxy, detections.confidence, labels):
                    count+=1
                    if label=="sports ball" or (label=="person" and polygon is not None and not region.accepts(box,polygon,margin=height*.015)):
                        continue
                    d = Detection(frame_no, ts, label, tuple(map(float, box)), float(score))
                    log.write(json.dumps(d.to_dict()) + "\n")
                    if label in ("hoop", "referee"):
                        draw(cv2, frame, box, f"{label} {score:.2f}", (0, 180, 255))
                if selected is not None:
                    box,score=selected
                    log.write(json.dumps(Detection(frame_no,ts,"sports ball",tuple(map(float,box)),score).to_dict())+"\n")
                    draw(cv2,frame,box,f"ball {score:.2f}",(0,180,255))
                if polygon is not None:
                    cv2.polylines(frame,[polygon.astype(np.int32)],True,(0,220,100),1)
                for (raw,box,_),score,(pid,team) in zip(observations,tracked.confidence,assignments):
                    d = Detection(frame_no,ts,"person_track",tuple(map(float,box)),float(score),pid,team,raw)
                    log.write(json.dumps(d.to_dict())+"\n")
                    if team is not None:
                        team_counts[team].add(pid)
                    color={1:(255,160,20),2:(50,80,255),None:(0,200,0)}[team]
                    draw(cv2,frame,box,f"ID {pid} / T{team}" if team else f"ID {pid}",color)
                writer.write(frame)
                processed += 1
        if not processed:
            raise ValueError("No frames processed")
        summary = {"frames_processed": processed, "raw_detections": count,
                   "elapsed_seconds": round(time.perf_counter() - start, 2),
                   "device": detector.device, "model": size, "custom_weights": bool(weights),
                   "source_fps": fps, "stride": stride,
                   "tracking": "provisional IDs with conservative short-gap stitching",
                   "ball_frames":ball_frames, "ball_candidates":ball_candidates, "ball_tiles":ball_tiles,
                   "tile_interval":tile_interval,"tile_search_frames":detector.tile_search_frames,
                   "court_region":bool(region),"excluded_people":excluded_people,
                   "identity_relinks":identities.relinks,
                   "provisional_team_counts":{k:len(v) for k,v in team_counts.items()},
                   "events_status": "not analyzed", "statistics_status": "not analyzed"}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        cap.release()
        if writer is not None:
            writer.release()

def draw(cv2, frame, box, label, color):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
