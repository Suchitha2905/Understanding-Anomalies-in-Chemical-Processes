from pathlib import Path

import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Reshape
from tensorflow.keras.optimizers import Adam

from task2_starter import prepare_operating_point, SENSORS


# ============================================================
# 1. CONFIGURATION
# ============================================================

OP = os.environ.get("DISTILL_OP", "OP10")

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "batch_distillation_dataset" / OP

MODEL_DIR = BASE_DIR / "models" / OP
RESULT_DIR = BASE_DIR / "results" / OP

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)

print("=" * 60)
print(f"TRAINING LSTM - {OP}")
print("=" * 60)


# ============================================================
# 2. DATA PREPARATION
# ============================================================

data = prepare_operating_point(DATASET_DIR)

X_train = np.asarray(data.train.X, dtype=np.float32)
y_train = np.asarray(data.train.y, dtype=np.float32)

X_normal = np.asarray(data.normal_test.X, dtype=np.float32)
y_normal = np.asarray(data.normal_test.y, dtype=np.float32)

X_anomalous = np.asarray(data.anomalous_test.X, dtype=np.float32)
y_anomalous = np.asarray(data.anomalous_test.y, dtype=np.float32)

HISTORY = X_train.shape[1]
HORIZON = y_train.shape[1]
N_SENSORS = X_train.shape[2]

print("\nTraining windows:", len(X_train))
print("Normal test windows:", len(X_normal))
print("Anomalous test windows:", len(X_anomalous))

print("\nTraining input shape:", X_train.shape)
print("Training target shape:", y_train.shape)


# ============================================================
# 3. BUILD LSTM MODEL
# ============================================================

model = Sequential([
    Input(shape=(HISTORY, N_SENSORS)),

    LSTM(32),

    Dense(HORIZON * N_SENSORS),

    Reshape((HORIZON, N_SENSORS))
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()


# ============================================================
# 4. TRAIN MODEL USING NORMAL DATA ONLY
# ============================================================

print("\nTraining LSTM model...")

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    shuffle=True,
    verbose=1
)

print("\nTraining completed successfully!")


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating normal predictions...")

normal_predictions = model.predict(
    X_normal,
    verbose=0
)

print("Generating anomalous predictions...")

anomalous_predictions = model.predict(
    X_anomalous,
    verbose=0
)


# ============================================================
# 6. CALCULATE ABSOLUTE PREDICTION ERRORS
# ============================================================

normal_errors = np.abs(
    y_normal - normal_predictions
)

anomalous_errors = np.abs(
    y_anomalous - anomalous_predictions
)


# ============================================================
# 7. SENSOR-WISE MAE
# ============================================================

normal_mae = normal_errors.mean(axis=(0, 1))

anomalous_mae = anomalous_errors.mean(axis=(0, 1))

sensor_results = pd.DataFrame({
    "Sensor": list(SENSORS),
    "Normal_MAE": normal_mae,
    "Anomalous_MAE": anomalous_mae
})

print("\nSensor-wise MAE:")

print(sensor_results.to_string(index=False))


# ============================================================
# 8. OVERALL MODEL PERFORMANCE
# ============================================================

overall_normal_mae = float(normal_errors.mean())

overall_anomalous_mae = float(anomalous_errors.mean())

print("\nOverall Normal MAE:", overall_normal_mae)

print("Overall Anomalous MAE:", overall_anomalous_mae)

overall_results = pd.DataFrame([{
    "Operating_Point": OP,
    "Model": "LSTM",
    "Normal_MAE": overall_normal_mae,
    "Anomalous_MAE": overall_anomalous_mae
}])


# ============================================================
# 9. SAVE TRAINED MODEL
# ============================================================

model_path = MODEL_DIR / "lstm_model.keras"

model.save(model_path)


# ============================================================
# 10. SAVE RESULTS
# ============================================================

sensor_results.to_csv(
    RESULT_DIR / "lstm_sensor_mae.csv",
    index=False
)

overall_results.to_csv(
    RESULT_DIR / "lstm_overall_mae.csv",
    index=False
)

pd.DataFrame(history.history).to_csv(
    RESULT_DIR / "lstm_training_history.csv",
    index=False
)

np.save(
    RESULT_DIR / "lstm_normal_predictions.npy",
    normal_predictions
)

np.save(
    RESULT_DIR / "lstm_anomalous_predictions.npy",
    anomalous_predictions
)

np.save(
    RESULT_DIR / "lstm_normal_errors.npy",
    normal_errors
)

np.save(
    RESULT_DIR / "lstm_anomalous_errors.npy",
    anomalous_errors
)

print("\nModel saved to:", model_path)
print("Results saved to:", RESULT_DIR)

print("\nLSTM COMPLETED SUCCESSFULLY!")