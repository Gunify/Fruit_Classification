def generate_recommendation(
    fruit: str,
    condition: str,
    decision: dict,
    fruit_confidence=None,
    freshness_confidence=None,
) -> dict:
    return {
        "fruit": fruit,
        "condition": condition,
        "decision": decision["decision"],
        "message": decision["message"],
        "fruit_confidence": fruit_confidence,
        "freshness_confidence": freshness_confidence,
    }

def display_result(result: dict) -> None:
    print("\\n========== FRUIT ASSESSMENT ==========")
    print(f"Fruit: {result['fruit']}")
    print(f"Visual condition: {result['condition']}")
    print(f"Decision: {result['decision']}")
    print(f"Recommendation: {result['message']}")
    if result.get("fruit_confidence") is not None:
        print(f"Fruit model confidence: {result['fruit_confidence']:.1%}")
    if result.get("freshness_confidence") is not None:
        print(f"Freshness model confidence: {result['freshness_confidence']:.1%}")
    print("Note: This is a visual estimate, not a food-safety guarantee.")
    print("=====================================\\n")
