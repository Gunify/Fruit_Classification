def make_decision(fruit: str, condition: str) -> dict:
    """
    Convert visual predictions into a conservative handling recommendation.
    This is not a food-safety test: visual images cannot establish that food is safe.
    """
    if fruit not in {"watermelon", "avocado", "orange"}:
        return {"decision": "manual_review", "message": "Fruit not confidently identified. Request manual inspection."}

    if condition == "rotten":
        return {"decision": "reject", "message": "Reject from sale and consumption; dispose of safely."}

    if condition == "fresh":
        return {"decision": "sell", "message": "Visually classified as fresh. Perform normal quality and safety checks before sale."}

    if condition == "overripe":
        if fruit == "avocado":
            return {"decision": "inspect", "message": "Inspect for mold, off-odors, and decay. Do not process if spoilage is present."}
        if fruit == "orange":
            return {"decision": "inspect", "message": "Inspect carefully before considering juice processing. Discard if mold or decay is present."}
        if fruit == "watermelon":
            return {"decision": "inspect", "message": "Inspect the flesh, smell, and texture. Do not assume processing is safe."}

    return {"decision": "manual_review", "message": "Condition is uncertain. Request manual inspection."}

def validate_decision(decision: dict) -> bool:
    return isinstance(decision, dict) and {"decision", "message"} <= decision.keys()
