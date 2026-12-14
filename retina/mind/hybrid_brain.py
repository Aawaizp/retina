"""Experimental cloud context and local shelf decisions, independent of the live loop."""


class HybridBrain:
    def __init__(self, planner, local):
        self.planner = planner
        self.local = local
        self.contexts = {}

    def prepare(self, shoppers):
        """Generate a batch of shopper contexts before starting their trips."""
        contexts = self.planner.plan(shoppers)
        self.contexts.update(contexts)
        return contexts

    def decide(self, shopper_id, state, options):
        """Ask the local model about the current shelf, using this shopper's context."""
        identifier = str(shopper_id)
        if identifier not in self.contexts:
            raise ValueError("shopper context has not been prepared")
        context = {**state, "plan": self.contexts[identifier]}
        decision = self.local.decide(context, options)
        return {**decision, "context_provider": self.contexts[identifier]["provider"],
                "context_model": self.contexts[identifier]["model"]}
