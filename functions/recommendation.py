
def generate_recommendation(
    fruit,
    condition,
    decision,
    fruit_confidence=0,
    condition_confidence=None,
    annotated_image=None,
):
    fruit_names = {
        "avocado": "Alpukat",
        "orange": "Jeruk",
        "watermelon": "Semangka",
        "unknown": "Tidak diketahui",
    }

    condition_names = {
        "matang": "Matang",
        "tidak_matang": "Belum matang",
        "busuk": "Busuk",
        "unknown": "Tidak diketahui",
    }

    decision_names = {
        "sell": "Layak dijual",
        "hold": "Simpan sementara",
        "reject": "Tidak layak dijual",
        "manual_review": "Perlu pemeriksaan manual",
    }

    # Terjemahan pesan keputusan
    message_translations = {
        "Fruit not confidently identified. Request manual inspection.":
            "Jenis buah tidak dapat diidentifikasi dengan yakin. "
            "Silakan lakukan pemeriksaan manual.",

        "Condition prediction is uncertain. Request manual inspection.":
            "Prediksi kondisi buah tidak meyakinkan. "
            "Silakan lakukan pemeriksaan manual.",

        "Reject from sale. Do not consume based on this visual assessment.":
            "Jangan dijual atau dikonsumsi hanya berdasarkan hasil pemeriksaan visual ini.",

        "Visually classified as ripe. Perform normal quality and safety checks before sale.":
            "Buah teridentifikasi matang secara visual. "
            "Lakukan pemeriksaan kualitas dan keamanan sebelum dijual.",

        "Hold for further ripening and inspect again before sale.":
            "Simpan sementara untuk proses pematangan lebih lanjut. "
            "Lakukan pemeriksaan ulang sebelum dijual.",

        "Visually classified as unripe. Hold for manual assessment; watermelons generally do not ripen significantly after harvest.":
            "Semangka teridentifikasi belum matang secara visual. "
            "Lakukan pemeriksaan manual karena semangka umumnya tidak mengalami pematangan signifikan setelah dipanen.",

        "This condition is not supported by the avocado model.":
            "Kondisi ini tidak didukung oleh model klasifikasi alpukat.",

        "Unrecognized condition. Request manual inspection.":
            "Kondisi buah tidak dikenali. Silakan lakukan pemeriksaan manual.",
    }

    if isinstance(decision, dict):
        decision_code = decision.get("decision", "manual_review")
        original_message = decision.get("message", "")
    else:
        decision_code = decision
        original_message = ""

    translated_message = message_translations.get(
        original_message,
        "Silakan lakukan pemeriksaan manual."
    )

    recommendation = decision_names.get(
        decision_code,
        "Perlu pemeriksaan manual"
    )
    if condition == "matang":
        try:
            fruit_confidence_value = float(fruit_confidence)
        except (TypeError, ValueError):
            fruit_confidence_value = 0.0
        if fruit_confidence_value > 0.90:
            recommendation = "Layak dijual, dijadikan Jus"

    if condition == "busuk":
        try:
            fruit_confidence_value = float(fruit_confidence)
        except (TypeError, ValueError):
            fruit_confidence_value = 0.0

        if fruit_confidence_value >= 0.80:
            discount = "Dibuang"
            discount_action = "Dibuang"
        else:
            discount = "50%"
            discount_action = "Dijual dengan diskon"
    else:
        discount = "Harga Normal"
        discount_action = "Harga Normal"

    return {
        "fruit": fruit_names.get(fruit, fruit),
        "condition": condition_names.get(condition, condition),
        "decision": recommendation,
        "message": translated_message,
        "fruit_confidence": fruit_confidence,
        "condition_confidence": condition_confidence,
        "diskon": discount,
        "discount_action": discount_action,
        "annotated_image": annotated_image,
    }


def display_result(result):
    print("\n" + "=" * 45)
    print("          HASIL PEMERIKSAAN BUAH")
    print("=" * 45)

    print(f"Jenis Buah         : {result['fruit']}")
    print(f"Kondisi Buah       : {result['condition']}")
    print(f"Keyakinan Jenis    : {result['fruit_confidence']:.2%}")

    if result["condition_confidence"] is not None:
        print(
            f"Keyakinan Kondisi  : "
            f"{result['condition_confidence']:.2%}"
        )

    print("-" * 45)
    print(f"Rekomendasi        : {result['decision']}")
    print(f"Diskon             : {result['diskon']}")
    print(f"Tindakan Diskon    : {result['discount_action']}")
    print(f"Keterangan         : {result['message']}")
    if result.get("annotated_image"):
        print(f"Gambar hasil       : {result['annotated_image']}")

    print("=" * 45 + "\n")
