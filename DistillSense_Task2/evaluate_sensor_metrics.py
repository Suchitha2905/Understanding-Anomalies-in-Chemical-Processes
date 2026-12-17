from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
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
        raise ValueError(f"Invalid flags in {column}")

    return flags


print("=" * 70)
print("SENSOR-SPECIFIC MODEL EVALUATION")
print("=" * 70)

for op in OPERATING_POINTS:

    print(f"\nOperating Point: {op}")

    op_dir = RESULTS_DIR / op
    op_metrics = []

    for prefix, model_name in MODELS.items():

        normal = pd.read_csv(
            op_dir / f"{prefix}_normal_detections.csv"
        )

        anomalous = pd.read_csv(
            op_dir / f"{prefix}_anomalous_detections.csv"
        )

        evaluation = pd.read_csv(
            op_dir / f"{prefix}_sensor_evaluation.csv"
        )

        for sensor in SENSORS:

            flag_column = f"{sensor}_flag"

            normal_flags = read_flags(normal, flag_column)

            anomalous_flags = read_flags(
                anomalous, flag_column
            )

            normal_count = len(normal)
            anomalous_count = len(anomalous)

            normal_flagged = int(normal_flags.sum())
            anomalous_flagged = int(anomalous_flags.sum())

            normal_flag_rate = (
                100 * normal_flagged / normal_count
            )

            anomalous_flag_rate = (
                100 * anomalous_flagged / anomalous_count
            )

            sensor_row = evaluation.loc[
                evaluation["Sensor"] == sensor
            ].iloc[0]

            row = {
                "Operating_Point": op,
                "Model": model_name,
                "Sensor": sensor,
                "Normal_MAE": sensor_row["Normal_MAE"],
                "Anomalous_MAE": sensor_row["Anomalous_MAE"],
                "Threshold": sensor_row["Threshold"],
                "Normal_Windows": normal_count,
                "Normal_Flagged_Windows": normal_flagged,
                "Normal_Flag_Rate_Percent": normal_flag_rate,
                "Anomalous_Run_Windows": anomalous_count,
                "Anomalous_Run_Flagged_Windows": anomalous_flagged,
                "Anomalous_Run_Flag_Rate_Percent": anomalous_flag_rate
            }

            op_metrics.append(row)
            all_metrics.append(row)

        print(f"  {model_name}: 11 sensors evaluated")

    pd.DataFrame(op_metrics).to_csv(
        op_dir / "sensor_metrics.csv",
        index=False
    )

summary = pd.DataFrame(all_metrics)

summary.to_csv(
    RESULTS_DIR / "sensor_metrics_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL SENSOR METRICS")
print("=" * 70)

display_columns = [
    "Operating_Point",
    "Model",
    "Sensor",
    "Normal_Flagged_Windows",
    "Normal_Flag_Rate_Percent",
    "Anomalous_Run_Flag_Rate_Percent"
]

print(
    summary[display_columns]
    .round(2)
    .to_string(index=False)
)

print("\nOperating points:",
      summary["Operating_Point"].nunique())

print("Models per operating point:",
      summary["Model"].nunique())

print("Sensors:", summary["Sensor"].nunique())

print("Total sensor evaluations:", len(summary))

assert len(summary) == 132

print("\nResults saved to:")
print(RESULTS_DIR / "sensor_metrics_summary.csv")

print("\nSENSOR METRICS COMPLETED SUCCESSFULLY!")