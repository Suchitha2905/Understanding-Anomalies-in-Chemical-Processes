from pathlib import Path
from datetime import time

import pandas as pd
import numpy as np
import yaml


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "batch_distillation_dataset"
RESULT_DIR = BASE_DIR / "results"

OPERATING_POINTS = [
    "OP10",
    "OP17",
    "OP18",
    "OP22",
    "OP29",
    "OP31"
]

MODELS = {
    "ridge": "Ridge Regression",
    "lstm": "LSTM"
}

all_event_results = []
all_summary_results = []
invalid_intervals = []


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def time_to_seconds(value):

    if isinstance(value, time):
        return (
            value.hour * 3600
            + value.minute * 60
            + value.second
        )

    h, m, s = map(
        float,
        str(value).strip().split(":")
    )

    return h * 3600 + m * 60 + s


def as_list(value):

    return value if isinstance(value, list) else [value]


def safe_divide(a, b):

    return a / b if b != 0 else np.nan


# ============================================================
# LOAD EXPERT ANNOTATIONS
# ============================================================

def load_annotations(op):

    folder = DATASET_DIR / op / "annotations"

    intervals = []

    for yaml_file in sorted(folder.glob("*.yaml")):

        with open(yaml_file, "r", encoding="utf-8") as file:
            document = yaml.safe_load(file)

        for anomaly in document.get("anomalies", []):

            anomaly_id = anomaly["id"]

            anomaly_class = anomaly.get(
                "class",
                "Unknown"
            )

            category = anomaly.get(
                "hasCategory",
                "Unknown"
            )

            beginnings = as_list(
                anomaly["hasBeginning"]
            )

            endings = as_list(
                anomaly["hasEnd"]
            )

            if len(beginnings) != len(endings):

                raise ValueError(
                    f"Mismatched timestamps: "
                    f"{op}, {anomaly_id}"
                )

            for beginning, ending in zip(
                beginnings,
                endings
            ):

                start = time_to_seconds(beginning)
                end = time_to_seconds(ending)

                # Preserve invalid annotation information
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
                    "Operating_Point": op,
                    "run_id": yaml_file.stem,
                    "Anomaly_ID": anomaly_id,
                    "Anomaly_Class": anomaly_class,
                    "Category": category,
                    "Event_Start": str(beginning),
                    "Event_End": str(ending),
                    "Start_Seconds": start,
                    "End_Seconds": end,
                    "Duration_Seconds": end - start
                })

    if not intervals:

        raise ValueError(
            f"No valid annotations found for {op}"
        )

    annotations = pd.DataFrame(intervals)

    # Remove repeated records of the same event interval
    annotations = annotations.drop_duplicates(
        subset=[
            "run_id",
            "Anomaly_ID",
            "Start_Seconds",
            "End_Seconds"
        ]
    )

    annotations = annotations.sort_values(
        [
            "run_id",
            "Anomaly_ID",
            "Start_Seconds"
        ]
    ).reset_index(drop=True)

    # Distinguish recurring intervals with the same anomaly ID
    annotations["Interval_Number"] = (
        annotations.groupby(
            ["run_id", "Anomaly_ID"]
        ).cumcount() + 1
    )

    annotations["Event_Interval_ID"] = (
        annotations["Anomaly_ID"]
        + "_"
        + annotations["Interval_Number"].astype(str)
    )

    return annotations


# ============================================================
# EVENT DETECTION EVALUATION
# ============================================================

for op in OPERATING_POINTS:

    print("\n" + "=" * 70)
    print(f"EVENT EVALUATION: {op}")
    print("=" * 70)

    annotations = load_annotations(op)

    print(
        "Unique anomaly IDs:",
        annotations["Anomaly_ID"].nunique()
    )

    print(
        "Valid event intervals:",
        len(annotations)
    )

    for prefix, model_name in MODELS.items():

        input_path = (
            RESULT_DIR / op /
            f"{prefix}_segment_evaluation.csv"
        )

        segments = pd.read_csv(input_path)

        segments["Detection_Seconds"] = (
            segments["detection_time"]
            .apply(time_to_seconds)
        )

        segments["Prediction"] = pd.to_numeric(
            segments["Prediction"],
            errors="raise"
        )

        if not segments["Prediction"].isin([0, 1]).all():

            raise ValueError(
                f"Invalid predictions: {op}, {model_name}"
            )

        model_event_results = []

        for _, event in annotations.iterrows():

            start = event["Start_Seconds"]
            end = event["End_Seconds"]

            # Select the corresponding recording
            run_segments = segments[
                segments["run_id"] == event["run_id"]
            ].copy()

            if run_segments.empty:

                raise ValueError(
                    f"Missing recording: "
                    f"{op}, {event['run_id']}"
                )

            # Select segments whose final observation
            # falls inside the annotated event
            event_segments = run_segments[
                (
                    run_segments["Detection_Seconds"]
                    >= start
                )
                &
                (
                    run_segments["Detection_Seconds"]
                    <= end
                )
            ].copy()

            event_segments = event_segments.sort_values(
                "Detection_Seconds"
            )

            available_segments = len(event_segments)

            detected_segments = event_segments[
                event_segments["Prediction"] == 1
            ]

            number_detected = len(detected_segments)

            # Default values
            first_detection = None
            detection_delay = np.nan

            # Determine event detection status
            if available_segments == 0:

                status = "Not evaluable"

            elif number_detected == 0:

                status = "Missed"

            else:

                status = "Detected"

                first_alarm = detected_segments.iloc[0]

                first_detection = first_alarm[
                    "detection_time"
                ]

                detection_delay = (
                    first_alarm["Detection_Seconds"]
                    - start
                )

            event_coverage = (
                safe_divide(
                    number_detected,
                    available_segments
                ) * 100
            )

            # Record event results
            result = {
                "Operating_Point": op,
                "Model": model_name,
                "run_id": event["run_id"],
                "Anomaly_ID": event["Anomaly_ID"],
                "Event_Interval_ID": event["Event_Interval_ID"],
                "Anomaly_Class": event["Anomaly_Class"],
                "Category": event["Category"],
                "Event_Start": event["Event_Start"],
                "Event_End": event["Event_End"],
                "Duration_Seconds": event["Duration_Seconds"],
                "Detection_Status": status,
                "First_Detection_Time": first_detection,
                "Detection_Delay_Seconds": detection_delay,
                "Available_Segments": available_segments,
                "Detected_Segments": number_detected,
                "Missed_Segments": (
                    available_segments - number_detected
                ),
                "Event_Coverage_Percent": event_coverage
            }

            model_event_results.append(result)

            all_event_results.append(result)

        # ====================================================
        # SAVE INDIVIDUAL MODEL EVENT RESULTS
        # ====================================================

        event_df = pd.DataFrame(model_event_results)

        event_df.to_csv(
            RESULT_DIR / op /
            f"{prefix}_event_detection.csv",
            index=False
        )

        # ====================================================
        # CALCULATE EVENT-LEVEL SUMMARY
        # ====================================================

        total_events = len(event_df)

        detected_events = int(
            (
                event_df["Detection_Status"]
                == "Detected"
            ).sum()
        )

        missed_events = int(
            (
                event_df["Detection_Status"]
                == "Missed"
            ).sum()
        )

        not_evaluable = int(
            (
                event_df["Detection_Status"]
                == "Not evaluable"
            ).sum()
        )

        evaluable_events = (
            detected_events + missed_events
        )

        assert (
            detected_events
            + missed_events
            + not_evaluable
            == total_events
        )

        detection_rate = (
            safe_divide(
                detected_events,
                evaluable_events
            ) * 100
        )

        delays = event_df.loc[
            event_df["Detection_Status"] == "Detected",
            "Detection_Delay_Seconds"
        ]

        summary_result = {
            "Operating_Point": op,
            "Model": model_name,
            "Unique_Anomaly_IDs": (
                annotations["Anomaly_ID"].nunique()
            ),
            "Total_Event_Intervals": total_events,
            "Evaluable_Events": evaluable_events,
            "Detected_Events": detected_events,
            "Missed_Events": missed_events,
            "Not_Evaluable_Events": not_evaluable,
            "Event_Detection_Rate_Percent": detection_rate,
            "Mean_Detection_Delay_Seconds": delays.mean(),
            "Median_Detection_Delay_Seconds": delays.median(),
            "Minimum_Detection_Delay_Seconds": delays.min(),
            "Maximum_Detection_Delay_Seconds": delays.max()
        }

        all_summary_results.append(summary_result)

        print(f"\nModel: {model_name}")
        print(f"Total event intervals: {total_events}")
        print(f"Evaluable events: {evaluable_events}")
        print(f"Detected events: {detected_events}")
        print(f"Missed events: {missed_events}")
        print(f"Not evaluable: {not_evaluable}")

        print(
            f"Event detection rate: "
            f"{detection_rate:.2f}%"
        )

        print(
            f"Mean detection delay: "
            f"{delays.mean():.2f} seconds"
        )

        print(
            f"Median detection delay: "
            f"{delays.median():.2f} seconds"
        )


# ============================================================
# SAVE COMBINED EVENT RESULTS
# ============================================================

event_results = pd.DataFrame(all_event_results)

event_results.to_csv(
    RESULT_DIR / "all_event_detection_results.csv",
    index=False
)

summary = pd.DataFrame(all_summary_results)

summary.to_csv(
    RESULT_DIR / "event_detection_summary.csv",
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
    RESULT_DIR / "event_annotation_issues.csv",
    index=False
)


# ============================================================
# FINAL TERMINAL OUTPUT
# ============================================================

print("\n" + "=" * 80)
print("FINAL EVENT DETECTION COMPARISON")
print("=" * 80)

display_columns = [
    "Operating_Point",
    "Model",
    "Total_Event_Intervals",
    "Detected_Events",
    "Missed_Events",
    "Not_Evaluable_Events",
    "Event_Detection_Rate_Percent",
    "Mean_Detection_Delay_Seconds"
]

print(
    summary[display_columns]
    .round(2)
    .to_string(index=False)
)

print("\nModels evaluated:", len(summary))

print(
    "Invalid annotation records skipped:",
    len(invalid_intervals)
)

print("\nResults saved to:")

print(
    RESULT_DIR / "event_detection_summary.csv"
)

print(
    RESULT_DIR / "all_event_detection_results.csv"
)

print("\nEVENT DETECTION EVALUATION COMPLETED SUCCESSFULLY!")