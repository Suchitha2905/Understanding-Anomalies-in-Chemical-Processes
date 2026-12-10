from pathlib import Path
import numpy as np
import pandas as pd

from task2_starter import (
    SENSORS,
    THRESHOLD_QUANTILE,
    prepare_operating_point,
    score_forecasts,
    forecast_mae,
    fit_thresholds,
    make_detections
)

# ============================================================
# 1. CONFIGURATION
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

summary = []
all_sensor_results = []

print("=" * 70)
print("DISTILLSENSE - SENSOR LEVEL ANOMALY DETECTION")
print("=" * 70)

# ============================================================
# 2. PROCESS EACH OPERATING POINT
# ============================================================

for op in OPERATING_POINTS:

    print("\n" + "=" * 70)
    print("OPERATING POINT:", op)
    print("=" * 70)

    # Prepare the data using the supervisor's original code

    data = prepare_operating_point(DATASET_DIR / op)

    folder = RESULT_DIR / op

    # ========================================================
    # 3. PROCESS BOTH MODELS
    # ========================================================

    for prefix, model_name in MODELS.items():

        print("\nModel:", model_name)

        # Load previously saved scaled predictions

        normal_predictions = np.load(
            folder / f"{prefix}_normal_predictions.npy"
        )

        anomalous_predictions = np.load(
            folder / f"{prefix}_anomalous_predictions.npy"
        )

        # Verify saved prediction dimensions

        if normal_predictions.shape != data.normal_test.y.shape:
            raise ValueError(
                f"{op} {model_name}: Normal prediction shape mismatch"
            )

        if anomalous_predictions.shape != data.anomalous_test.y.shape:
            raise ValueError(
                f"{op} {model_name}: Anomalous prediction shape mismatch"
            )

        # ====================================================
        # 4. VERIFY SAVED PREDICTION ERRORS
        # ====================================================

        normal_saved_errors = np.load(
            folder / f"{prefix}_normal_errors.npy"
        )

        anomalous_saved_errors = np.load(
            folder / f"{prefix}_anomalous_errors.npy"
        )

        np.testing.assert_allclose(
            np.abs(normal_saved_errors),
            np.abs(data.normal_test.y - normal_predictions),
            rtol=1e-5,
            atol=1e-6
        )

        np.testing.assert_allclose(
            np.abs(anomalous_saved_errors),
            np.abs(data.anomalous_test.y - anomalous_predictions),
            rtol=1e-5,
            atol=1e-6
        )

        # ====================================================
        # 5. CALCULATE SENSOR SCORES IN ORIGINAL UNITS
        # ====================================================

        normal_scores = score_forecasts(
            data.normal_test,
            normal_predictions,
            data.scaler
        )

        anomalous_scores = score_forecasts(
            data.anomalous_test,
            anomalous_predictions,
            data.scaler
        )

        # ====================================================
        # 6. CALCULATE SENSOR-WISE MAE
        # ====================================================

        normal_mae = forecast_mae(normal_scores)

        anomalous_mae = forecast_mae(anomalous_scores)

        # ====================================================
        # 7. FIT SENSOR-SPECIFIC THRESHOLDS
        # ====================================================

        thresholds = fit_thresholds(normal_scores)

        # ====================================================
        # 8. GENERATE TIMESTAMP-BASED DETECTIONS
        # ====================================================

        normal_detections = make_detections(
            data.normal_test,
            normal_scores,
            thresholds
        )

        anomalous_detections = make_detections(
            data.anomalous_test,
            anomalous_scores,
            thresholds
        )

        # ====================================================
        # 9. SAVE DETECTION RESULTS
        # ====================================================

        normal_detections.to_csv(
            folder / f"{prefix}_normal_detections.csv",
            index=False
        )

        anomalous_detections.to_csv(
            folder / f"{prefix}_anomalous_detections.csv",
            index=False
        )

        # ====================================================
        # 10. SAVE SENSOR PERFORMANCE
        # ====================================================

        sensor_results = pd.DataFrame({
            "Sensor": list(SENSORS),
            "Normal_MAE": normal_mae.to_numpy(),
            "Anomalous_MAE": anomalous_mae.to_numpy(),
            "Threshold": thresholds.to_numpy()
        })

        sensor_results["Normal_Flagged_Windows"] = [
            int(normal_detections[f"{sensor}_flag"].sum())
            for sensor in SENSORS
        ]

        sensor_results["Anomalous_Flagged_Windows"] = [
            int(anomalous_detections[f"{sensor}_flag"].sum())
            for sensor in SENSORS
        ]

        sensor_results.to_csv(
            folder / f"{prefix}_sensor_evaluation.csv",
            index=False
        )

        thresholds.to_csv(
            folder / f"{prefix}_sensor_thresholds.csv",
            index_label="Sensor"
        )

        combined_sensor_results = sensor_results.copy()

        combined_sensor_results.insert(
            0, "Model", model_name
        )

        combined_sensor_results.insert(
            0, "Operating_Point", op
        )

        all_sensor_results.append(combined_sensor_results)

        # ====================================================
        # 11. CALCULATE SUMMARY
        # ====================================================

        normal_count = int(
            normal_detections["detected"].sum()
        )

        anomalous_count = int(
            anomalous_detections["detected"].sum()
        )

        normal_rate = float(
            normal_detections["detected"].mean() * 100
        )

        anomalous_rate = float(
            anomalous_detections["detected"].mean() * 100
        )

        summary.append({
            "Operating_Point": op,
            "Model": model_name,
            "Threshold_Percentile": THRESHOLD_QUANTILE * 100,
            "Normal_Windows": len(normal_detections),
            "Anomalous_Run_Windows": len(anomalous_detections),
            "Normal_Flagged_Windows": normal_count,
            "Anomalous_Run_Flagged_Windows": anomalous_count,
            "Normal_Flag_Rate_Percent": normal_rate,
            "Anomalous_Run_Flag_Rate_Percent": anomalous_rate
        })

        print("\nSensor evaluation:")

        print(
            sensor_results.round(4).to_string(index=False)
        )

        print(
            f"\nNormal windows flagged: "
            f"{normal_count}/{len(normal_detections)}"
        )

        print(
            f"Anomalous run windows flagged: "
            f"{anomalous_count}/{len(anomalous_detections)}"
        )

        print(
            f"Anomalous run flag rate: "
            f"{anomalous_rate:.2f}%"
        )

        print("\nSTATUS: SUCCESS")

# ============================================================
# 12. SAVE COMBINED RESULTS
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULT_DIR / "sensor_detection_summary.csv",
    index=False
)

all_sensors_df = pd.concat(
    all_sensor_results,
    ignore_index=True
)

all_sensors_df.to_csv(
    RESULT_DIR / "all_sensor_evaluation.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL SENSOR DETECTION SUMMARY")
print("=" * 70)

print(summary_df.round(4).to_string(index=False))

print("\nModels processed:", len(summary_df))

print("Sensor evaluations:", len(all_sensors_df))

print("Threshold percentile:", THRESHOLD_QUANTILE * 100)

print("\nResults saved to:", RESULT_DIR)

print("\nSENSOR LEVEL ANOMALY DETECTION COMPLETED!")