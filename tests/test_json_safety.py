import json

from src.json_safety import make_json_safe

def run_tests():

    original = {
        "learning_rate": float("nan"),
        "dropout": float("inf"),
        "weight_decay": float("-inf"),
        "nested": [
            0.001,
            None,
            {"value": float("nan")}
        ]
    }

    cleaned = make_json_safe(original)

    assert cleaned["learning_rate"] == "NaN"
    assert cleaned["dropout"] == "Infinity"
    assert cleaned["weight_decay"] == "-Infinity"

    assert cleaned["nested"][0] == 0.001
    assert cleaned["nested"][1] is None
    assert cleaned["nested"][2]["value"] == "NaN"

    print("PASS: Non-finite values handled")

    serialized = json.dumps(
        cleaned,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == cleaned

    print("PASS: Strict JSON serialization")

    valid = {
        "learning_rate": 0.001,
        "dropout": 0.1,
        "weight_decay": 0.01
    }

    assert make_json_safe(valid) == valid

    print("PASS: Valid parameters preserved")

    print("\nALL JSON SAFETY TESTS PASSED")

if __name__ == "__main__":
    run_tests()