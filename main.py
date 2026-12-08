import argparse
import json
from basket_engine.pipeline import analyze

def main():
    parser = argparse.ArgumentParser(description="Real basketball video detection prototype")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", default="output")
    parser.add_argument("--model", choices=["nano", "small"], default="nano")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--threshold", type=float, default=.35)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--weights", help="Trusted local fine-tuned RF-DETR checkpoint; match --model size")
    parser.add_argument("--ball-threshold",type=float,default=.15)
    parser.add_argument("--ball-tiles",action="store_true",help="Search overlapping crops when full-frame ball confidence is low")
    parser.add_argument("--court-region",help="Manual normalized court polygon/keyframes JSON")
    parser.add_argument("--tile-interval",type=int,default=4)
    parser.add_argument("--ball-acquire",type=float,default=.30)
    args = parser.parse_args()
    print(json.dumps(analyze(args.video, args.output, args.model, args.threshold,
        args.device, args.stride, args.max_frames, args.weights,args.ball_threshold,args.ball_tiles,args.court_region,args.tile_interval,args.ball_acquire), indent=2))

if __name__ == "__main__":
    main()
