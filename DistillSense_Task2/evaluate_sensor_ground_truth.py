from pathlib import Path
import pandas as pd
import numpy as np
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "batch_distillation_dataset"
RESULTS_DIR = BASE_DIR / "results"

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

all_metrics = []
all_intervals = []
quality_issues = []


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def as_list(value):
    return value if isinstance(value, list) else [value]


def time_to_seconds(value):
    parts = str(value).strip().split(":")

    if len(parts) != 3:
        raise ValueError(f"Invalid timestamp: {value}")

    h, m, s = map(float, parts)

    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError(f"Invalid timestamp: {value}")

    return h * 3600 + m * 60 + s


def safe_divide(a, b):
    return a / b if b > 0 else np.nan


def read_flags(frame, column):
    flags = (
        frame[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False
        })
    )

    if flags.isna().any():
        raise ValueError(f"Invalid flags: {column}")

    return flags


# --------------------------------------------------
# EXTRACT EXPERT SENSOR IDS
# --------------------------------------------------

def extract_sensor_ids(node):

    sensors = set()

    if isinstance(node, dict):

        for key, value in node.items():

            if key == "Sensor":

                for item in as_list(value):

                    if isinstance(item, dict):
                        sensor_id = item.get("id")

                        if sensor_id:
                            sensors.add(str(sensor_id))

                    elif isinstance(item, str):
                        sensors.add(item)

            sensors.update(extract_sensor_ids(value))

    elif isinstance(node, list):

        for item in node:
            sensors.update(extract_sensor_ids(item))

    return sensors


# --------------------------------------------------
# LOAD EXPERT ANNOTATIONS
# --------------------------------------------------

def load_annotations(op):

    folder = DATA_DIR / op / "annotations"
    records = []

    files = sorted(folder.glob("*.yaml"))

    if not files:
        raise FileNotFoundError(folder)

    for file in files:

        with open(file, "r", encoding="utf-8") as f:
            document = yaml.load(f, Loader=yaml.BaseLoader)

        for anomaly in document.get("anomalies", []):

            anomaly_id = anomaly.get("id", "Unknown")
            anomaly_class = anomaly.get("class", "Unknown")
            category = anomaly.get("hasCategory", "Unknown")

            expert_sensors = extract_sensor_ids(anomaly)

            beginnings = as_list(anomaly.get("hasBeginning"))
            endings = as_list(anomaly.get("hasEnd"))

            base_record = {
                "Operating_Point": op,
                "run_id": file.stem,
                "Anomaly_ID": anomaly_id,
                "Anomaly_Class": anomaly_class,
                "Category": category,
                "Sensors": ", ".join(sorted(expert_sensors))
            }

            if len(beginnings) != len(endings):

                quality_issues.append({
                    **base_record,
                    "Issue": "Mismatched beginning and ending lists"
                })

                continue

            for beginning, ending in zip(beginnings, endings):

                try:
                    start = time_to_seconds(beginning)
                    end = time_to_seconds(ending)

                except (ValueError, TypeError):

                    quality_issues.append({
                        **base_record,
                        "Beginning": beginning,
                        "Ending": ending,
                        "Issue": "Invalid timestamp format"
                    })

                    continue

                if end < start:

                    quality_issues.append({
                        **base_record,
                        "Beginning": beginning,
                        "Ending": ending,
                        "Issue": "Ending occurs before beginning"
                    })

                    continue

                # Retain intervals even if the expert sensor
                # is outside our modelled sensor set.

                for sensor in expert_sensors or {"Unknown"}:

                    records.append({
                        **base_record,
                        "Sensor": sensor,
                        "Modelled_Sensor": sensor in SENSORS,
                        "Beginning": beginning,
                        "Ending": ending,
                        "Start_Seconds": start,
                        "End_Seconds": end
                    })

    columns = [
        "Operating_Point", "run_id", "Anomaly_ID",
        "Anomaly_Class", "Category", "Sensors",
        "Sensor", "Modelled_Sensor", "Beginning",
        "Ending", "Start_Seconds", "End_Seconds"
    ]

    return pd.DataFrame(
        records, columns=columns
    ).drop_duplicates()


# --------------------------------------------------
# SENSOR-SPECIFIC WINDOW CLASSIFICATION
# --------------------------------------------------

def evaluate_windows(detections, annotations, sensor):

    result = detections[
        [
            "run_id",
            "target_start_s",
            "target_end_s",
            "target_start_time",
            "detection_time"
        ]
    ].copy()

    flags = read_flags(detections, f"{sensor}_flag")

    result["Sensor"] = sensor
    result["Score"] = detections[f"{sensor}_score"]
    result["Threshold"] = detections[f"{sensor}_threshold"]
    result["Flagged"] = flags

    labels = []
    matching_ids = []

    for _, row in result.iterrows():

        start = time_to_seconds(row["target_start_time"])
        end = time_to_seconds(row["detection_time"])

        if end < start:
            raise ValueError("Recording crosses midnight")

        run_annotations = annotations[
            annotations["run_id"] == row["run_id"]
        ]

        overlaps = run_annotations[
            (run_annotations["Start_Seconds"] <= end)
            &
            (run_annotations["End_Seconds"] >= start)
        ]

        confirmed = overlaps[
            (overlaps["Sensor"] == sensor)
            &
            (overlaps["Anomaly_Class"] == "ConfirmedAnomaly")
        ]

        if not confirmed.empty:

            label = "Confirmed sensor anomaly"

        elif not overlaps.empty:

            label = "Other documented anomaly"

        elif any(
            issue["Operating_Point"]
            == annotations.attrs["Operating_Point"]
            and issue["run_id"] == row["run_id"]
            for issue in quality_issues
        ):

            label = "Annotation quality uncertain"

        else:

            label = "Outside documented intervals"

        labels.append(label)

        matching_ids.append(
            ", ".join(sorted(overlaps["Anomaly_ID"].unique()))
        )

    result["Reference_Label"] = labels
    result["Matching_Anomaly_IDs"] = matching_ids

    confirmed = (
        result["Reference_Label"] == "Confirmed sensor anomaly"
    )

    outside = (
        result["Reference_Label"] == "Outside documented intervals"
    )

    result["Classification"] = np.select(
        [
            confirmed & flags,
            confirmed & ~flags,
            outside & flags,
            outside & ~flags,
            flags
        ],
        [
            "TP",
            "FN",
            "Potential false alarm",
            "Unflagged outside annotations",
            "Flagged uncertain window"
        ],
        default="Unflagged uncertain window"
    )

    return result


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

print("=" * 70)
print("SENSOR-SPECIFIC EXPERT ANNOTATION EVALUATION")
print("=" * 70)

for op in OPERATING_POINTS:

    print(f"\nOperating Point: {op}")

    annotations = load_annotations(op)
    annotations.attrs["Operating_Point"] = op

    all_intervals.append(annotations)

    op_dir = RESULTS_DIR / op
    op_metrics = []

    for prefix, model_name in MODELS.items():

        normal = pd.read_csv(
            op_dir / f"{prefix}_normal_detections.csv"
        )

        anomalous = pd.read_csv(
            op_dir / f"{prefix}_anomalous_detections.csv"
        )

        model_windows = []

        for sensor in SENSORS:

            evaluated = evaluate_windows(
                anomalous,
                annotations,
                sensor
            )

            evaluated["Operating_Point"] = op
            evaluated["Model"] = model_name

            model_windows.append(evaluated)

            counts = evaluated["Classification"].value_counts()

            tp = int(counts.get("TP", 0))
            fn = int(counts.get("FN", 0))

            potential_fp = int(
                counts.get("Potential false alarm", 0)
            )

            outside_unflagged = int(
                counts.get("Unflagged outside annotations", 0)
            )

            uncertain = int(
                counts.get("Flagged uncertain window", 0)
                +
                counts.get("Unflagged uncertain window", 0)
            )

            confirmed_windows = tp + fn

            outside_windows = (
                potential_fp + outside_unflagged
            )

            normal_flags = read_flags(
                normal,
                f"{sensor}_flag"
            )

            normal_alarm_count = int(normal_flags.sum())

            recall = safe_divide(tp, tp + fn)

            # These are annotation-relative proxy metrics,
            # not independently verified precision or F1.

            if confirmed_windows > 0 and outside_windows > 0:

                precision_proxy = safe_divide(
                    tp, tp + potential_fp
                )

                f1_proxy = safe_divide(
                    2 * tp,
                    2 * tp + potential_fp + fn
                )

            else:

                precision_proxy = np.nan
                f1_proxy = np.nan

            row = {
                "Operating_Point": op,
                "Model": model_name,
                "Sensor": sensor,

                "Total_Anomalous_Run_Windows": len(anomalous),

                "Confirmed_Anomaly_Windows": confirmed_windows,

                "TP": tp,
                "FN": fn,

                "Potential_False_Alarms": potential_fp,

                "Outside_Annotation_Windows": outside_windows,

                "Unflagged_Outside_Annotations":
                    outside_unflagged,

                "Uncertain_Windows": uncertain,

                "Recall": recall,

                "Annotation_Precision_Proxy":
                    precision_proxy,

                "Annotation_F1_Proxy":
                    f1_proxy,

                "Normal_Calibration_Windows": len(normal),

                "Normal_Calibration_Alarms":
                    normal_alarm_count,

                "Normal_Calibration_Alarm_Rate_Percent":
                    100 * safe_divide(
                        normal_alarm_count,
                        len(normal)
                    ),

                "Outside_Annotation_Flag_Rate_Percent":
                    100 * safe_divide(
                        potential_fp,
                        outside_windows
                    ),

                "Expert_Evaluation_Available":
                    confirmed_windows > 0
            }

            op_metrics.append(row)
            all_metrics.append(row)

        pd.concat(
            model_windows,
            ignore_index=True
        ).to_csv(
            op_dir / f"{prefix}_sensor_ground_truth.csv",
            index=False
        )

        print(f"  {model_name}: 11 sensors evaluated")

    pd.DataFrame(op_metrics).to_csv(
        op_dir / "sensor_ground_truth_metrics.csv",
        index=False
    )


# --------------------------------------------------
# SAVE FINAL RESULTS
# --------------------------------------------------

summary = pd.DataFrame(all_metrics)

summary.to_csv(
    RESULTS_DIR / "sensor_ground_truth_summary.csv",
    index=False
)

interval_summary = pd.concat(
    all_intervals,
    ignore_index=True
)

interval_summary.to_csv(
    RESULTS_DIR / "expert_sensor_intervals.csv",
    index=False
)

quality_report = pd.DataFrame(
    quality_issues,
    columns=[
        "Operating_Point",
        "run_id",
        "Anomaly_ID",
        "Anomaly_Class",
        "Category",
        "Sensors",
        "Beginning",
        "Ending",
        "Issue"
    ]
)

quality_report.to_csv(
    RESULTS_DIR / "annotation_quality_report.csv",
    index=False
)

print("\n" + "=" * 70)
print("EXPERT EVALUATION SUMMARY")
print("=" * 70)

display_columns = [
    "Operating_Point",
    "Model",
    "Sensor",
    "TP",
    "FN",
    "Potential_False_Alarms",
    "Recall",
    "Annotation_Precision_Proxy",
    "Annotation_F1_Proxy"
]

supported = summary[
    summary["Expert_Evaluation_Available"]
]

print(
    supported[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nOperating points:",
      summary["Operating_Point"].nunique())

print("Models:", summary["Model"].nunique())

print("Sensors:", summary["Sensor"].nunique())

print("Total sensor evaluations:", len(summary))

print("Evaluations with confirmed expert windows:",
      len(supported))

print("Annotation quality issues:",
      len(quality_issues))

print("Valid expert sensor intervals:",
      len(interval_summary))

assert len(summary) == 132

print("\nResults saved successfully!")

print("\nSENSOR GROUND TRUTH EVALUATION COMPLETED!")