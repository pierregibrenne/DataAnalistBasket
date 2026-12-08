"""Local Qwen3-VL inference on timestamped groups of annotated frames."""
import json
from pathlib import Path
from .events import parse_proposals, flag_duplicates

DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROMPT = """You are reviewing a basketball video. Images are ordered in time, not independent photos.
Identify only clearly visible basketball events that actually occur in this clip.
The ID labels are temporary tracking IDs, not jersey numbers.
Use only a visible ID on the actor at the chosen frame, or null if uncertain.
Return only JSON: {"events":[{"frame":0,"player_id":null,"action":"made_shot","shot_type":null}]}
frame is the zero-based image index where the action occurs (shot release for shots).
Allowed actions: made_shot, missed_shot, offensive_rebound, defensive_rebound, assist, steal, block, turnover.
Use shot_type free_throw, two, three, or null if unknown or not a shot.
A made shot requires visible evidence of the outcome. A rebound requires a missed shot and recovery.
Do not infer a player's identity from clothing alone. No duplicate events. If none are clear return {"events":[]}."""

def make_messages(images, times, ids):
    content = []
    for i, (image, ts, visible) in enumerate(zip(images, times, ids)):
        content += [{"type": "text", "text": f"Frame {i}, {ts} ms; visible IDs: {sorted(visible)}"},
                    {"type": "image", "image": image}]
    content.append({"type": "text", "text": PROMPT})
    return [{"role": "user", "content": content}]

class QwenRecognizer:
    def __init__(self, model_id=DEFAULT_MODEL, device="auto", adapter=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from .runtime import resolve_device
        device = resolve_device(device)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, size={"shortest_edge":4096,"longest_edge":256*32*32})
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, attn_implementation="eager", low_cpu_mem_usage=True).to(device)
        if adapter:
            from peft import PeftConfig, PeftModel
            if PeftConfig.from_pretrained(adapter).base_model_name_or_path != model_id:
                raise ValueError("Adapter was trained against a different base model")
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def predict(self, images, times, ids, max_new_tokens=512):
        import torch
        text = self.processor.apply_chat_template(make_messages(images, times, ids),
                                                  tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)[0]

def read_tracks(path):
    tracks = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["label"] == "person_track":
                tracks.setdefault(d["timestamp_ms"], set()).add(d["track_id"])
    return tracks

def recognize(annotated, detections, output, model_id=DEFAULT_MODEL, device="auto",
              clip_seconds=6, samples_per_second=3, max_clips=None, adapter=None):
    """Read the video produced by main.py, which starts at original timestamp zero."""
    import bisect
    import cv2
    from PIL import Image
    if clip_seconds <= 0 or samples_per_second <= 0 or (max_clips is not None and max_clips <= 0):
        raise ValueError("Clip length and sampling frequency must be positive")
    tracks = read_tracks(detections)
    keys = sorted(tracks)
    cap = cv2.VideoCapture(str(annotated))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open annotated video")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "events.json").unlink(missing_ok=True)
    events, errors = [], []
    windows = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            raise ValueError("Invalid frame rate")
        step = max(1, round(fps / samples_per_second))
        span = max(1, round(fps * clip_seconds))
        model = QwenRecognizer(model_id, device, adapter)
        frames, times, ids = [], [], []
        frame_no = -1
        with (out / "recognition_raw.jsonl").open("w", encoding="utf-8") as raw:
            def flush():
                nonlocal windows
                if not frames:
                    return
                response = model.predict(frames, times, ids)
                raw.write(json.dumps({"window": windows, "timestamps_ms": times, "response": response}) + "\n")
                raw.flush()
                try:
                    events.extend(parse_proposals(response, times, ids, f"clip{windows}"))
                except (ValueError, TypeError) as exc:
                    errors.append({"window": windows, "error": str(exc)})
                windows += 1
                frames.clear()
                times.clear()
                ids.clear()
            while max_clips is None or windows < max_clips:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                if frame_no and frame_no % span == 0:
                    flush()
                    if max_clips is not None and windows >= max_clips:
                        break
                if frame_no % step:
                    continue
                ts = round(frame_no * 1000 / fps)
                j = bisect.bisect_left(keys, ts)
                candidates = keys[max(0, j-1):j+1]
                nearest = min(candidates, key=lambda k: abs(k-ts)) if candidates else None
                visible = tracks[nearest] if nearest is not None and abs(nearest-ts) <= max(5, 500 / fps) else set()
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((768, 768))
                frames.append(image)
                times.append(ts)
                ids.append(visible)
            if max_clips is None or windows < max_clips:
                flush()
        flag_duplicates(events)
        result = {"model": model_id, "adapter": str(adapter) if adapter else None, "status": "unreviewed_proposals", "windows": windows,
                  "parse_errors": errors, "events": events}
        (out / "events.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return {"windows": windows, "proposed_events": len(events), "parse_errors": len(errors)}
    finally:
        cap.release()
