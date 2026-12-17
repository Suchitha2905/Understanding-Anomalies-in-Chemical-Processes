from pathlib import Path
from collections import Counter
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "batch_distillation_dataset"

OPERATING_POINTS = [
    "OP10",
    "OP17",
    "OP18",
    "OP22",
    "OP29",
    "OP31"
]

print("=" * 60)
print("EXPERT ANNOTATION ANALYSIS")
print("=" * 60)

for op in OPERATING_POINTS:

    annotation_dir = DATASET_DIR / op / "annotations"
    yaml_files = sorted(annotation_dir.glob("*.yaml"))

    classes = Counter()
    unique_ids = set()

    print(f"\nOperating Point: {op}")
    print("-" * 40)

    if not yaml_files:
        print("No annotation files found.")
        continue

    for file in yaml_files:

        with open(file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        for anomaly in data.get("anomalies", []):

            anomaly_id = anomaly["id"]
            anomaly_class = anomaly["class"]

            key = (anomaly_id, anomaly_class)

            if key not in unique_ids:
                unique_ids.add(key)
                classes[anomaly_class] += 1

    print("Annotation files:", len(yaml_files))
    print("Confirmed anomalies:", classes["ConfirmedAnomaly"])
    print("Other anomalies:", classes["Anomaly"])
    print("Total unique anomaly IDs:",
          len({key[0] for key in unique_ids}))

print("\n" + "=" * 60)
print("ANNOTATION ANALYSIS COMPLETED!")
print("=" * 60)