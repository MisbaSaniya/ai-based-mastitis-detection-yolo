# ============================================================
# COW & MASTITIS DETECTION - YOLOv8 TRAINING
# ============================================================
#
# Classes:
# 0 - Cow_Feeding
# 1 - Cow_drinking_water
# 2 - Cow_lying
# 3 - Cow_standing
# 4 - Healthy_udder
# 5 - Lumpy_infected_cow
# 6 - Mastitis_infected_udder
#
# ============================================================

from pathlib import Path
from ultralytics import YOLO

# ============================================================
# DATASET
# ============================================================

# Change this path if your downloaded Roboflow folder
# has a different name.
DATASET_YAML = "data.yaml"

# ============================================================
# YOLOv8 MODEL
# ============================================================

# Nano model - suitable for normal computers
MODEL = "yolov8n.pt"

# Other options:
# MODEL = "yolov8s.pt"
# MODEL = "yolov8m.pt"
# MODEL = "yolov8l.pt"
# MODEL = "yolov8x.pt"

# ============================================================
# TRAINING SETTINGS
# ============================================================

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 8

# NVIDIA GPU:
DEVICE = 0

# For CPU training use:
# DEVICE = "cpu"
# BATCH_SIZE = 4

WORKERS = 2

# ============================================================
# OUTPUT
# ============================================================

PROJECT_NAME = "runs/cow_mastitis"
RUN_NAME = "yolov8n_training"

# ============================================================
# CHECK DATASET
# ============================================================

if not Path(DATASET_YAML).exists():

    print("\nERROR: Dataset YAML file not found!")
    print("----------------------------------------")
    print("Expected:")
    print(DATASET_YAML)
    print("----------------------------------------")
    print("Make sure you downloaded the Roboflow")
    print("dataset in YOLOv8 format.")
    print()
    print("If the folder name is different, change:")
    print("DATASET_YAML = r'YOUR_FOLDER\\data.yaml'")
    print()

    raise FileNotFoundError(DATASET_YAML)

# ============================================================
# DISPLAY SETTINGS
# ============================================================

print()
print("=" * 70)
print("        COW & MASTITIS DETECTION - YOLOv8")
print("=" * 70)

print("Dataset      :", DATASET_YAML)
print("Model        :", MODEL)
print("Epochs       :", EPOCHS)
print("Image Size   :", IMAGE_SIZE)
print("Batch Size   :", BATCH_SIZE)
print("Device       :", DEVICE)
print("Workers      :", WORKERS)

print("=" * 70)
print()

# ============================================================
# LOAD YOLOv8 MODEL
# ============================================================

print("Loading YOLOv8 model...")

model = YOLO(MODEL)

# ============================================================
# START TRAINING
# ============================================================

print()
print("Starting training...")
print()

results = model.train(

    # Dataset
    data=DATASET_YAML,

    # Training
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    # Pretrained model
    pretrained=True,

    # Optimizer
    optimizer="auto",

    # Early stopping
    patience=20,

    # Hardware
    device=DEVICE,
    workers=WORKERS,

    # Memory
    cache=False,

    # Output
    project=PROJECT_NAME,
    name=RUN_NAME,

    # Generate graphs
    plots=True,

    # Verbose output
    verbose=True
)

# ============================================================
# TRAINING COMPLETE
# ============================================================

print()
print("=" * 70)
print("             TRAINING COMPLETED")
print("=" * 70)

print()
print("Best trained model:")
print()
print(
    "runs/cow_mastitis/yolov8n_training/weights/best.pt"
)

print()
print("Last trained model:")
print()
print(
    "runs/cow_mastitis/yolov8n_training/weights/last.pt"
)

print()
print("Use best.pt for prediction.")
print("=" * 70)
