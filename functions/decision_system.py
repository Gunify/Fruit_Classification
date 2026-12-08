
def make_decision(fruit: str, condition: str) -> dict:
    """
    Generate a handling recommendation from visual classifications.

    Visual classification cannot establish food safety.
    """

    condition = {
        "fresh": "matang",
        "ripe": "matang",
        "unripe": "tidak_matang",
        "rotten": "busuk",
    }.get(condition, condition)

    if fruit not in {"avocado", "orange", "watermelon"}:
        return {
            "decision": "manual_review",
            "message": "Fruit not confidently identified. Request manual inspection."
        }

    if condition == "unknown":
        return {
            "decision": "manual_review",
            "message": "Condition prediction is uncertain. Request manual inspection."
        }

    if condition == "overripe":
        return {
            "decision": "inspect",
            "message": "Overripe fruit requires manual inspection before sale or consumption.",
        }

    if condition == "busuk":
        return {
            "decision": "reject",
            "message": "Reject from sale. Do not consume based on this visual assessment."
        }

    if condition == "matang":
        return {
            "decision": "sell",
            "message": "Visually classified as ripe. Perform normal quality and safety checks before sale."
        }

    if condition == "tidak_matang":
        if fruit == "orange":
            message = "Hold for further ripening and inspect again before sale."
        elif fruit == "watermelon":
            message = "Visually classified as unripe. Hold for manual assessment; watermelons generally do not ripen significantly after harvest."
        else:
            return {
                "decision": "manual_review",
                "message": "This condition is not supported by the avocado model."
            }

        return {
            "decision": "hold",
            "message": message
        }

    return {
        "decision": "manual_review",
        "message": "Unrecognized condition. Request manual inspection."
    }


def validate_decision(decision: dict) -> bool:
    return (
        isinstance(decision, dict)
        and {"decision", "message"} <= decision.keys()
    )
