import argparse
from pathlib import Path
from basket_engine.review import build_review_page

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Generate an offline basketball event review page")
    p.add_argument("--events", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--raw", help="Recognition window log; defaults to recognition_raw.jsonl next to events")
    a=p.parse_args()
    print(build_review_page(a.events,a.video,a.output,a.raw or Path(a.events).with_name("recognition_raw.jsonl")))
