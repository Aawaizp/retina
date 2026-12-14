"""Prepare and persist one day's synthetic shopper context before opening the store."""

import json


def _check_context(value):
    if not isinstance(value, dict):
        raise ValueError("shopper context must be an object")
    if any(not isinstance(value.get(field), str) or not value[field].strip() for field in ("provider", "model")):
        raise ValueError("shopper context needs a provider and model")
    json.dumps(value, allow_nan=False)


def prepare_contexts(memory, day, shoppers, planner):
    """Return per-NPC contexts, reuse today's saved contexts, and persist new ones.

    Inputs must contain JSON-safe synthetic facts, requirements and memory. IDs
    are nonnegative integers so they map unambiguously to the memory database.
    The caller controls the day's transaction and may roll it back. Provider and
    model configuration must be checked against the run before calling.
    """
    if type(day) is not int or day < 0:
        raise ValueError("day must be a nonnegative integer")
    shoppers = list(shoppers)
    ids = []
    for shopper in shoppers:
        if not isinstance(shopper, dict) or type(shopper.get("id")) is not int or shopper["id"] < 0:
            raise ValueError("each shopper needs a nonnegative integer id")
        if not all(field in shopper for field in ("facts", "requirements", "memory")):
            raise ValueError("shopper needs facts, requirements and memory")
        ids.append(shopper["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate shopper id")
    json.dumps(shoppers, allow_nan=False)

    result, missing = {}, []
    for shopper in shoppers:
        npc = shopper["id"]
        saved = memory.shopper_context(npc, day)
        if saved is None:
            missing.append(shopper)
        else:
            _check_context(saved)
            # Older saved contexts contain only a mission and style. A trip
            # planner also needs the grounded, catalog-checked product list.
            candidate_products = shopper.get("candidate_products")
            if candidate_products is not None:
                allowed = {item.get("product") for item in candidate_products if isinstance(item, dict)}
                selected = saved.get("shopping_list")
                required = set(shopper.get("essential_product_ids", []))
                selected_ids = {item.get("product") for item in selected if isinstance(item, dict)} \
                    if isinstance(selected, list) else set()
                if (not isinstance(selected, list) or not required.issubset(selected_ids)
                        or not selected_ids.issubset(allowed)):
                    missing.append(shopper)
                    continue
            result[str(npc)] = saved
    if not missing:
        return result

    contexts = planner.plan(missing)
    expected = {str(s["id"]) for s in missing}
    if not isinstance(contexts, dict) or set(contexts) != expected:
        raise ValueError("planner did not return exactly one context per missing shopper")
    for context in contexts.values():
        _check_context(context)

    db = memory.db
    started_transaction = not db.in_transaction
    if started_transaction:
        db.execute("BEGIN")  # releasing a top-level savepoint would otherwise commit the day
    db.execute("SAVEPOINT retina_context_batch")
    try:
        for shopper in missing:
            npc = shopper["id"]
            memory.add_shopper_context(npc, day, contexts[str(npc)])
        db.execute("RELEASE SAVEPOINT retina_context_batch")
    except BaseException:
        db.execute("ROLLBACK TO SAVEPOINT retina_context_batch")
        db.execute("RELEASE SAVEPOINT retina_context_batch")
        if started_transaction:
            db.rollback()
        raise
    result.update(contexts)
    return result
