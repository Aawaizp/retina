"""Exercise one fictional shopper through cloud context and a local shelf decision."""

import argparse
import json
import time

from retina.mind.context_planner import ContextPlanner
from retina.mind.hybrid_brain import HybridBrain
from retina.mind.local_brain import LocalBrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("groq", "gemini"), required=True)
    parser.add_argument("--local-model", default="llama3.2:3b")
    args = parser.parse_args()
    brain = HybridBrain(ContextPlanner(args.provider), LocalBrain(model=args.local_model))
    contexts = brain.prepare([{"id": "example", "facts": {"household_size": 2},
                               "requirements": {"needs": ["milk"], "budget": 8}}])
    started = time.monotonic()
    action = brain.decide("example", {"remaining_budget": 8}, [
        {"product": 1, "name": "Milk", "price": 3.50, "in_stock": True},
        {"product": 2, "name": "Oat drink", "price": 5.00, "in_stock": True},
    ])
    print(json.dumps({"context": contexts["example"], "decision": action,
                      "local_seconds": round(time.monotonic() - started, 2)}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
