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
    args = parser.parse_args()
    print(json.dumps(analyze(args.video, args.output, args.model, args.threshold,
        args.device, args.stride, args.max_frames), indent=2))

if __name__ == "__main__":
    main()
