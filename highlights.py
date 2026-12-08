import argparse
import json
from basket_engine.highlights import export_highlights

if __name__=="__main__":
    p=argparse.ArgumentParser(description="Export basketball highlights using event timestamps")
    p.add_argument("--video",required=True)
    p.add_argument("--events",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--before",type=float,default=3)
    p.add_argument("--after",type=float,default=4)
    p.add_argument("--player",type=int)
    p.add_argument("--include-proposed",action="store_true")
    a=p.parse_args()
    print(json.dumps(export_highlights(a.video,a.events,a.output,a.before,a.after,a.include_proposed,a.player),indent=2))
