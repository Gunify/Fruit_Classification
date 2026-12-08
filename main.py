from pathlib import Path
from functions.image_processing import load_image, validate_image, preprocess_image
from functions.fruit_identification import identify_fruit
from functions.freshness_classification import classify_freshness
from functions.decision_system import make_decision
from functions.recommendation import generate_recommendation, display_result
from models.fruit_model import load_fruit_model
from models.freshness_model import load_freshness_model

BASE_DIR = Path(__file__).resolve().parent

def main(image_path: str) -> dict:
    """Run the complete fruit assessment pipeline on one image."""
    image = load_image(image_path)
    if image is None or not validate_image(image):
        raise ValueError(f"Could not load a valid image: {image_path}")

    # Load models once per application run. For a web app, move these
    # calls to application startup and reuse the model objects.
    fruit_model = load_fruit_model()
    freshness_model = load_freshness_model()

    processed_image = preprocess_image(image)

    fruit_result = identify_fruit(processed_image, fruit_model)
    if not fruit_result["success"]:
        result = generate_recommendation(
            fruit="unknown", condition="unknown",
            decision=make_decision("unknown", "unknown"),
            fruit_confidence=fruit_result["confidence"],
            freshness_confidence=None,
        )
        display_result(result)
        return result

    freshness_result = classify_freshness(processed_image, freshness_model)
    if not freshness_result["success"]:
        result = generate_recommendation(
            fruit=fruit_result["fruit"], condition="unknown",
            decision=make_decision(fruit_result["fruit"], "unknown"),
            fruit_confidence=fruit_result["confidence"],
            freshness_confidence=freshness_result["confidence"],
        )
        display_result(result)
        return result

    decision = make_decision(fruit_result["fruit"], freshness_result["condition"])
    result = generate_recommendation(
        fruit=fruit_result["fruit"],
        condition=freshness_result["condition"],
        decision=decision,
        fruit_confidence=fruit_result["confidence"],
        freshness_confidence=freshness_result["confidence"],
    )
    display_result(result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fruit visual quality assessment")
    parser.add_argument("image", help="Path to a fruit image")
    args = parser.parse_args()
    main(args.image)
