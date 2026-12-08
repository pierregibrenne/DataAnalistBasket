import argparse
import json
from basket_engine.evaluation import evaluate, load_events

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Evaluate against manually labeled events from a held-out match")
    p.add_argument("--predictions",required=True)
    p.add_argument("--truth",required=True)
    p.add_argument("--tolerance-ms",type=int,default=1000)
    p.add_argument("--require-player",action="store_true",help="IDs must have been aligned to the same roster first")
    a=p.parse_args()
    print(json.dumps(evaluate(load_events(a.predictions),load_events(a.truth),
                              a.tolerance_ms,a.require_player),indent=2))
