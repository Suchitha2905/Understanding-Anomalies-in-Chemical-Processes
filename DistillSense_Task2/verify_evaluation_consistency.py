from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"

OPERATING_POINTS = [
    "OP10", "OP17", "OP18",
    "OP22", "OP29", "OP31"
]

print("=" * 65)
print("CROSS-MODEL EVALUATION CONSISTENCY CHECK")
print("=" * 65)

passed = 0

for op in OPERATING_POINTS:

    ridge = pd.read_csv(
        RESULT_DIR / op / "ridge_segment_evaluation.csv"
    )

    lstm = pd.read_csv(
        RESULT_DIR / op / "lstm_segment_evaluation.csv"
    )

    columns = [
        "run_id",
        "target_start_s",
        "target_end_s",
        "target_start_time",
        "detection_time",
        "Ground_Truth"
    ]

    same_count = len(ridge) == len(lstm)

    same_segments = ridge[columns[:-1]].equals(
        lstm[columns[:-1]]
    )

    same_labels = ridge[columns].equals(
        lstm[columns]
    )

    print(f"\n{op}")
    print(f"Ridge segments: {len(ridge)}")
    print(f"LSTM segments: {len(lstm)}")
    print(f"Same segment count: {same_count}")
    print(f"Same segment timestamps: {same_segments}")
    print(f"Same ground-truth labels: {same_labels}")

    if same_count and same_segments and same_labels:
        print("STATUS: PASSED")
        passed += 1
    else:
        print("STATUS: FAILED")

print("\n" + "=" * 65)
print(f"Operating points passed: {passed}/6")

if passed == 6:
    print("ALL CONSISTENCY CHECKS PASSED!")
else:
    print("SOME CHECKS REQUIRE REVIEW.")

print("=" * 65)