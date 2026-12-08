
def generate_recommendation(
    fruit: str,
    condition: str,
    decision: dict,
    fruit_confidence=None,
    condition_confidence=None,
) -> dict:

    return {
        "fruit": fruit,
        "condition": condition,
        "decision": decision["decision"],
        "message": decision["message"],
        "fruit_confidence": fruit_confidence,
        "condition_confidence": condition_confidence,
    }


def display_result(result: dict) -> None:
    print("\n========== FRUIT ASSESSMENT ==========")

    print(f"Fruit: {result['fruit']}")
    print(f"Visual condition: {result['condition']}")
    print(f"Decision: {result['decision']}")
    print(f"Recommendation: {result['message']}")

    if result.get("fruit_confidence") is not None:
        print(
            f"Fruit confidence: "
            f"{result['fruit_confidence']:.1%}"
        )

    if result.get("condition_confidence") is not None:
        print(
            f"Condition confidence: "
            f"{result['condition_confidence']:.1%}"
        )

    print("Note: Visual classification is not a food-safety guarantee.")
    print("=====================================\n")
