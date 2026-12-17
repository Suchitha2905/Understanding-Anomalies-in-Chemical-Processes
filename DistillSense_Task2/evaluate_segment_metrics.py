from pathlib import Path
from datetime import time
import pandas as pd
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "batch_distillation_dataset"
RESULT_DIR = BASE_DIR / "results"

OPERATING_POINTS = [
    "OP10", "OP17", "OP18",
    "OP22", "OP29", "OP31"
]

MODELS = {
    "ridge": "Ridge Regression",
    "lstm": "LSTM"
}

SENSORS = [
    "FT703", "FT704", "FYI702",
    "PDI701", "PDI702", "PY23",
    "T703", "T705", "T709",
    "T711", "T712"
]

all_results = []
invalid_intervals = []


# Convert timestamps into seconds
def time_to_seconds(value):

    if isinstance(value, time):
        return (
            value.hour * 3600
            + value.minute * 60
            + value.second
        )

    h, m, s = map(float, str(value).strip().split(":"))

    return h * 3600 + m * 60 + s


def as_list(value):
    return value if isinstance(value, list) else [value]


def safe_divide(a, b):
    return a / b if b != 0 else np.nan


# Load expert annotation intervals
def load_annotations(op):

    folder = DATASET_DIR / op / "annotations"

    intervals = []

    for yaml_file in sorted(folder.glob("*.yaml")):

        with open(yaml_file, "r", encoding="utf-8") as file:
            document = yaml.safe_load(file)

        for anomaly in document.get("anomalies", []):

            anomaly_id = anomaly["id"]

            beginnings = as_list(anomaly["hasBeginning"])
            endings = as_list(anomaly["hasEnd"])

            if len(beginnings) != len(endings):
                raise ValueError(
                    f"Mismatched timestamps: {op}, {anomaly_id}"
                )

            for beginning, ending in zip(beginnings, endings):

                start = time_to_seconds(beginning)
                end = time_to_seconds(ending)

                # Record invalid annotations without changing them
                if end < start:

                    invalid_intervals.append({
                        "Operating_Point": op,
                        "Anomaly_ID": anomaly_id,
                        "Beginning": beginning,
                        "Ending": ending,
                        "Issue": "Ending occurs before beginning"
                    })

                    continue

                intervals.append({
                    "run_id": yaml_file.stem,
                    "Anomaly_ID": anomaly_id,
                    "Anomaly_Class": anomaly.get("class"),
                    "Start_Seconds": start,
                    "End_Seconds": end
                })

    if not intervals:
        raise ValueError(f"No valid annotations found for {op}")

    return pd.DataFrame(intervals).drop_duplicates()


# Evaluate every operating point
for op in OPERATING_POINTS:

    print("\n" + "=" * 65)
    print(f"EVALUATING {op}")
    print("=" * 65)

    annotations = load_annotations(op)

    print(f"Valid annotation records: {len(annotations)}")

    for prefix, model_name in MODELS.items():

        file_path = (
            RESULT_DIR / op /
            f"{prefix}_anomalous_detections.csv"
        )

        detections = pd.read_csv(file_path)

        # Ground truth:
        # Final reading of the forecast segment
        # falls inside a valid annotated event.

        actual_labels = []
        matching_ids = []

        for _, row in detections.iterrows():

            detection_seconds = time_to_seconds(
                row["detection_time"]
            )

            run_annotations = annotations[
                annotations["run_id"] == row["run_id"]
            ]

            if run_annotations.empty:
                raise ValueError(
                    f"No annotations for {op}: {row['run_id']}"
                )

            matches = run_annotations[
                (
                    run_annotations["Start_Seconds"]
                    <= detection_seconds
                )
                &
                (
                    run_annotations["End_Seconds"]
                    >= detection_seconds
                )
            ]

            actual_labels.append(int(not matches.empty))

            matching_ids.append(
                ", ".join(sorted(matches["Anomaly_ID"].unique()))
            )

        detections["Ground_Truth"] = actual_labels
        detections["Matching_Anomaly_IDs"] = matching_ids

        # Model prediction:
        # At least one of the 11 sensors exceeds its threshold.

        flag_columns = [
            f"{sensor}_flag" for sensor in SENSORS
        ]

        flags = detections[flag_columns].apply(
            lambda column: column.astype(str).str.lower().map({
                "true": True,
                "false": False,
                "1": True,
                "0": False
            })
        )

        if flags.isna().any().any():
            raise ValueError(
                f"Invalid sensor flags: {op}, {model_name}"
            )

        detections["Prediction"] = (
            flags.any(axis=1).astype(int)
        )

        detections["Number_of_Sensors_Flagged"] = (
            flags.sum(axis=1)
        )

        actual = detections["Ground_Truth"]
        predicted = detections["Prediction"]

        # Confusion matrix counts

        tp = int(((actual == 1) & (predicted == 1)).sum())

        tn = int(((actual == 0) & (predicted == 0)).sum())

        fp = int(((actual == 0) & (predicted == 1)).sum())

        fn = int(((actual == 1) & (predicted == 0)).sum())

        total = len(detections)

        assert tp + tn + fp + fn == total

        # Standard classification metrics

        precision = safe_divide(tp, tp + fp)

        recall = safe_divide(tp, tp + fn)

        f1 = safe_divide(
            2 * tp,
            2 * tp + fp + fn
        )

        accuracy = safe_divide(tp + tn, total)

        specificity = safe_divide(tn, tn + fp)

        false_positive_rate = safe_divide(fp, fp + tn)

        # Classification for every segment

        detections["Classification"] = np.select(
            [
                (actual == 1) & (predicted == 1),
                (actual == 0) & (predicted == 0),
                (actual == 0) & (predicted == 1),
                (actual == 1) & (predicted == 0)
            ],
            ["TP", "TN", "FP", "FN"],
            default="Unknown"
        )

        # Save individual segment results

        output_path = (
            RESULT_DIR / op /
            f"{prefix}_segment_evaluation.csv"
        )

        detections.to_csv(output_path, index=False)

        # Store model summary

        all_results.append({
            "Operating_Point": op,
            "Model": model_name,
            "Total_Segments": total,
            "Annotated_Anomaly_Segments": tp + fn,
            "Outside_Annotation_Segments": tn + fp,
            "Detected_Segments": tp + fp,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "Accuracy": accuracy,
            "Specificity": specificity,
            "False_Positive_Rate": false_positive_rate
        })

        print(f"\nModel: {model_name}")
        print(f"Total segments: {total}")
        print(f"TP: {tp}")
        print(f"TN: {tn}")
        print(f"FP: {fp}")
        print(f"FN: {fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Accuracy: {accuracy:.4f}")


# Save combined results

summary = pd.DataFrame(all_results)

summary.to_csv(
    RESULT_DIR / "segment_metrics_summary.csv",
    index=False
)

invalid_report = pd.DataFrame(
    invalid_intervals,
    columns=[
        "Operating_Point",
        "Anomaly_ID",
        "Beginning",
        "Ending",
        "Issue"
    ]
)

invalid_report.to_csv(
    RESULT_DIR / "segment_annotation_issues.csv",
    index=False
)


# Display final summary

print("\n" + "=" * 80)
print("FINAL SEGMENT-LEVEL MODEL COMPARISON")
print("=" * 80)

display_columns = [
    "Operating_Point",
    "Model",
    "TP",
    "TN",
    "FP",
    "FN",
    "Precision",
    "Recall",
    "F1_Score",
    "Accuracy"
]

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nModels evaluated:", len(summary))

print(
    "Invalid annotation records skipped:",
    len(invalid_intervals)
)

print("\nResults saved to:")
print(RESULT_DIR / "segment_metrics_summary.csv")

print("\nSEGMENT EVALUATION COMPLETED SUCCESSFULLY!")