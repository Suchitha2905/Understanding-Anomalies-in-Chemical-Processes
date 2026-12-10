from pathlib import Path

import os
import numpy as np
import pandas as pd
import joblib


from sklearn.linear_model import Ridge
from task2_starter import prepare_operating_point, SENSORS


# ==========================================
# 1. Configuration
# ==========================================

OP = os.environ.get("DISTILL_OP", "OP10")

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "batch_distillation_dataset" / OP

MODEL_DIR = BASE_DIR / "models" / OP
RESULT_DIR = BASE_DIR / "results" / OP

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Prepare data
# ==========================================

print("=" * 60)
print(f"TRAINING RIDGE REGRESSION - {OP}")
print("=" * 60)

data = prepare_operating_point(DATASET_PATH)

X_train = data.train.X
y_train = data.train.y

X_normal = data.normal_test.X
y_normal = data.normal_test.y

X_anomalous = data.anomalous_test.X
y_anomalous = data.anomalous_test.y

print("\nTraining windows:", len(X_train))
print("Normal test windows:", len(X_normal))
print("Anomalous test windows:", len(X_anomalous))


# ==========================================
# 3. Reshape data for Ridge Regression
# ==========================================

X_train_flat = X_train.reshape(len(X_train), -1)
y_train_flat = y_train.reshape(len(y_train), -1)

X_normal_flat = X_normal.reshape(len(X_normal), -1)

X_anomalous_flat = X_anomalous.reshape(
    len(X_anomalous), -1
)

print("\nReshaped training inputs:", X_train_flat.shape)
print("Reshaped training targets:", y_train_flat.shape)


# ==========================================
# 4. Train Ridge Regression
# ==========================================

model = Ridge(alpha=1.0)

print("\nTraining Ridge Regression...")

model.fit(X_train_flat, y_train_flat)

print("Training completed successfully!")


# ==========================================
# 5. Generate predictions
# ==========================================

normal_predictions = model.predict(X_normal_flat)

anomalous_predictions = model.predict(
    X_anomalous_flat
)

normal_predictions = normal_predictions.reshape(
    y_normal.shape
)

anomalous_predictions = anomalous_predictions.reshape(
    y_anomalous.shape
)


# ==========================================
# 6. Calculate MAE for each sensor
# ==========================================

normal_errors = np.abs(
    y_normal - normal_predictions
)

anomalous_errors = np.abs(
    y_anomalous - anomalous_predictions
)

normal_mae = normal_errors.mean(axis=(0, 1))

anomalous_mae = anomalous_errors.mean(axis=(0, 1))

results = pd.DataFrame({
    "Sensor": list(SENSORS),
    "Normal_MAE": normal_mae,
    "Anomalous_MAE": anomalous_mae
})

print("\nSensor-wise MAE:")
print(results.to_string(index=False))

print("\nOverall Normal MAE:", normal_errors.mean())

print(
    "Overall Anomalous MAE:",
    anomalous_errors.mean()
)


# ==========================================
# 7. Save trained model
# ==========================================

model_path = MODEL_DIR / "ridge_model.joblib"

joblib.dump(model, model_path)


# ==========================================
# 8. Save results
# ==========================================

results.to_csv(
    RESULT_DIR / "ridge_sensor_mae.csv",
    index=False
)

np.save(
    RESULT_DIR / "ridge_normal_predictions.npy",
    normal_predictions
)

np.save(
    RESULT_DIR / "ridge_anomalous_predictions.npy",
    anomalous_predictions
)

np.save(
    RESULT_DIR / "ridge_normal_errors.npy",
    normal_errors
)

np.save(
    RESULT_DIR / "ridge_anomalous_errors.npy",
    anomalous_errors
)

print("\nModel saved to:", model_path)
print("Results saved to:", RESULT_DIR)

print("\nRIDGE REGRESSION COMPLETED SUCCESSFULLY!")