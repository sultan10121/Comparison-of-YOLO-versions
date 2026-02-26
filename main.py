# benchmark_compare.py

import time
import torch
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
import glob
import os
import urllib.request

# -----------------------------
# CONFIGURATION
# -----------------------------
DATASET_DIR = "dataset/images"  # folder for images
RESULTS_DIR = "results"         # folder for results
os.makedirs(DATASET_DIR, exist_ok=True)  # create folders if they don't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

RUNS = 5  # number of runs per image
DEVICE = "cpu"  # change to "cuda" if you have GPU

# -----------------------------
# Prepare IMAGE_LIST
# -----------------------------
# If local dataset exists, use it
local_images = glob.glob(os.path.join(DATASET_DIR, "*.jpg")) + glob.glob(os.path.join(DATASET_DIR, "*.png"))
if local_images:
    IMAGE_LIST = local_images
else:
    # fallback to example images from the internet
    IMAGE_LIST = [
        "https://ultralytics.com/images/bus.jpg",
        "https://ultralytics.com/images/zidane.jpg"
    ]
    # download them locally for reuse
    for i, url in enumerate(IMAGE_LIST):
        filename = os.path.join(DATASET_DIR, f"example_{i}.jpg")
        if not os.path.exists(filename):
            urllib.request.urlretrieve(url, filename)
    IMAGE_LIST = glob.glob(os.path.join(DATASET_DIR, "*.jpg"))

print(f"Found {len(IMAGE_LIST)} images to process.")

# -----------------------------
# YOLOv8 Benchmark
# -----------------------------
def benchmark_yolov8():
    print("\nBenchmarking YOLOv8...")
    model = YOLO("yolov8n.pt")
    model.to(DEVICE)

    total_time = 0
    total_persons = 0
    total_images = 0

    for img in IMAGE_LIST:
        for _ in range(RUNS):
            start = time.time()
            results = model(img, verbose=False)
            end = time.time()
            total_time += (end - start)
            total_persons += sum(1 for box in results[0].boxes if int(box.cls) == 0)
            total_images += 1

    avg_time = total_time / total_images
    fps = 1 / avg_time
    return avg_time, fps, total_persons

# -----------------------------
# YOLOv5 Benchmark
# -----------------------------
def benchmark_yolov5():
    print("\nBenchmarking YOLOv5...")
    model = torch.hub.load("ultralytics/yolov5", "yolov5s", verbose=False)
    model.to(DEVICE)

    total_time = 0
    total_persons = 0
    total_images = 0

    for img in IMAGE_LIST:
        for _ in range(RUNS):
            start = time.time()
            results = model(img)
            end = time.time()
            total_time += (end - start)
            total_persons += sum(1 for cls in results.xyxy[0][:, -1] if int(cls) == 0)
            total_images += 1

    avg_time = total_time / total_images
    fps = 1 / avg_time
    return avg_time, fps, total_persons

# -----------------------------
# Run Benchmark
# -----------------------------
v8_time, v8_fps, v8_persons = benchmark_yolov8()
v5_time, v5_fps, v5_persons = benchmark_yolov5()

# -----------------------------
# Save Results
# -----------------------------
data = [
    ["YOLOv8n", v8_time, v8_fps, v8_persons],
    ["YOLOv5s", v5_time, v5_fps, v5_persons]
]

df = pd.DataFrame(data, columns=["Model", "Avg Inference Time (s)", "FPS", "Total Person Detections"])
df.to_csv(os.path.join(RESULTS_DIR, "benchmark_results.csv"), index=False)
print("\nFinal Results:")
print(df)

# -----------------------------
# Plot Graph
# -----------------------------
plt.figure()
plt.bar(df["Model"], df["FPS"], color=["blue", "orange"])
plt.xlabel("Model")
plt.ylabel("FPS")
plt.title("YOLO Version FPS Comparison")
plt.savefig(os.path.join(RESULTS_DIR, "fps_comparison.png"))
plt.show()

print(f"\nResults saved in {RESULTS_DIR}/benchmark_results.csv and fps_comparison.png")