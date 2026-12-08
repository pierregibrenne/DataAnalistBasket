"""Run both local models and produce an explicitly provisional analysis."""
import argparse
import gc
import json
from pathlib import Path
from basket_engine.pipeline import analyze
from basket_engine.recognition import recognize, DEFAULT_MODEL
from basket_engine.report import build_report

def main():
    p = argparse.ArgumentParser(description="Experimental end-to-end basketball analysis")
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True, help="New or empty output directory")
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    p.add_argument("--detector", choices=["nano","small"], default="nano")
    p.add_argument("--weights", help="Trusted local RF-DETR checkpoint")
    p.add_argument("--action-model", default=DEFAULT_MODEL)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--max-clips", type=int)
    p.add_argument("--adapter", help="Local PEFT adapter for Qwen")
    p.add_argument("--samples-per-second", type=float, default=3)
    p.add_argument("--calibration")
    p.add_argument("--ball-threshold",type=float,default=.15)
    p.add_argument("--ball-tiles",action="store_true")
    p.add_argument("--court-region",help="Manual normalized court polygon/keyframes JSON")
    p.add_argument("--tile-interval",type=int,default=4)
    p.add_argument("--ball-acquire",type=float,default=.30)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        p.error("Choose a new or empty output directory to avoid mixing runs")
    detection = analyze(a.video, out, a.detector, .35, a.device, a.stride, a.max_frames, a.weights,a.ball_threshold,a.ball_tiles,a.court_region,a.tile_interval,a.ball_acquire)
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    actions = recognize(out/"annotated.mp4", out/"detections.jsonl", out,
                        a.action_model, a.device, 6, a.samples_per_second, a.max_clips, a.adapter)
    report = build_report(out/"events.json", out/"detections.jsonl", out/"report",
                          a.calibration, include_proposed=True)
    result = {"status":"experimental_unreviewed", "detection":detection,
              "recognition":actions, "report":report}
    (out/"analysis.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
