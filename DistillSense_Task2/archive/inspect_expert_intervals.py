from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "batch_distillation_dataset"

OPERATING_POINTS = [
    "OP10",
    "OP17",
    "OP18",
    "OP22",
    "OP29",
    "OP31"
]

MODEL_SENSORS = {
    "FT703", "FT704", "FYI702",
    "PDI701", "PDI702", "PY23",
    "T703", "T705", "T709",
    "T711", "T712"
}


def find_sensors(obj):

    sensors = set()

    if isinstance(obj, dict):

        for key, value in obj.items():

            if key == "Sensor" and isinstance(value, dict):

                sensor_id = value.get("id")

                if sensor_id:
                    sensors.add(str(sensor_id))

            sensors.update(find_sensors(value))

    elif isinstance(obj, list):

        for item in obj:
            sensors.update(find_sensors(item))

    return sensors


print("=" * 70)
print("EXPERT ANOMALY INTERVAL INSPECTION")
print("=" * 70)

for op in OPERATING_POINTS:

    print("\n" + "=" * 70)
    print("OPERATING POINT:", op)
    print("=" * 70)

    annotation_dir = DATA_DIR / op / "annotations"

    files = sorted(annotation_dir.glob("*.yaml"))

    for file in files:

        print("\nAnnotation file:", file.name)

        with open(file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        anomalies = data.get("anomalies", [])

        for anomaly in anomalies:

            anomaly_id = anomaly.get("id")
            anomaly_class = anomaly.get("class")
            category = anomaly.get("hasCategory")

            beginning = anomaly.get("hasBeginning")
            ending = anomaly.get("hasEnd")

            sensors = find_sensors(anomaly)

            available_sensors = sensors & MODEL_SENSORS
            unavailable_sensors = sensors - MODEL_SENSORS

            print("-" * 60)

            print("Anomaly ID:", anomaly_id)
            print("Class:", anomaly_class)
            print("Category:", category)

            print("Beginning:", beginning)
            print("Ending:", ending)

            print("Beginning type:",
                  type(beginning).__name__)

            print("Ending type:",
                  type(ending).__name__)

            print("Expert sensors:",
                  sorted(sensors))

            print("Modelled expert sensors:",
                  sorted(available_sensors))

            print("Unmodelled expert sensors:",
                  sorted(unavailable_sensors))

print("\n" + "=" * 70)
print("EXPERT INTERVAL INSPECTION COMPLETED!")
print("=" * 70)