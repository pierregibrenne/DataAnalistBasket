"""Build a private, offline review page. No server, upload or external assets."""
import json
import os
from pathlib import Path
from urllib.parse import quote

def load_review(events_path, raw_path=None):
    data = json.loads(Path(events_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ValueError("Expected an object containing events")
    ids = set()
    for event in data["events"]:
        key = event.get("event_id")
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError("Event IDs must be unique non-empty strings")
        ids.add(key)
        if type(event.get("timestamp_ms")) is not int or event["timestamp_ms"] < 0:
            raise ValueError("Invalid event timestamp")
        status = event.get("review_status")
        if status not in ("pending", "confirmed", "rejected"):
            status = "confirmed" if event.get("confirmed") is True else "pending"
        event["review_status"] = status
        event["confirmed"] = status == "confirmed"
    windows = []
    if raw_path and Path(raw_path).is_file():
        with Path(raw_path).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                times = row.get("timestamps_ms")
                if isinstance(times, list) and times and all(type(t) is int for t in times):
                    windows.append({"window":row["window"], "start_ms":min(times),
                                    "end_ms":max(times)})
    data["review_windows"] = windows
    data.setdefault("reviewed_windows", [])
    data["status"] = "human_review"
    return data

def build_review_page(events_path, video_path, output, raw_path=None):
    video = Path(video_path).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    output = Path(output).resolve()
    if output.suffix.lower() != ".html":
        raise ValueError("Output must be an HTML file")
    output.parent.mkdir(parents=True, exist_ok=True)
    data = load_review(events_path, raw_path)
    # A JSON script element must never contain a literal closing script tag.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    url = quote(os.path.relpath(video, output.parent).replace(os.sep, "/"))
    template = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    page = template.replace("__VIDEO_URL__", url).replace("__REVIEW_DATA__", payload)
    output.write_text(page, encoding="utf-8")
    return output
