import argparse
import json
from basket_engine.recognition import recognize, DEFAULT_MODEL
from basket_engine.report import build_report

def main():
    p = argparse.ArgumentParser(description="Experimental action recognition and reviewed/provisional reports")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("recognize")
    a.add_argument("--video", default="output/annotated.mp4")
    a.add_argument("--detections", default="output/detections.jsonl")
    a.add_argument("--output", default="output")
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    a.add_argument("--clip-seconds", type=float, default=6)
    a.add_argument("--samples-per-second", type=float, default=3)
    a.add_argument("--max-clips", type=int)
    a.add_argument("--adapter", help="Local PEFT adapter trained for the chosen base model")
    r = sub.add_parser("report")
    r.add_argument("--events", default="output/events.json")
    r.add_argument("--detections", default="output/detections.jsonl")
    r.add_argument("--output", default="output/report")
    r.add_argument("--calibration")
    r.add_argument("--include-proposed", action="store_true")
    args = p.parse_args()
    if args.command == "recognize":
        result = recognize(args.video,args.detections,args.output,args.model,args.device,
                           args.clip_seconds,args.samples_per_second,args.max_clips,args.adapter)
    else:
        result = build_report(args.events,args.detections,args.output,args.calibration,args.include_proposed)
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
