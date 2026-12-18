# Bird Species Detection with YOLO26n

End-to-end object detection pipeline trained on a custom 8-species bird dataset (`320` images, `355` bounding boxes) using **Ultralytics YOLO26n**, then exported and benchmarked across **PyTorch**, **ONNX Runtime**, **Apple CoreML**, and **NVIDIA TensorRT**.

## What We Set Out to Solve

1. **Custom Local Dataset Collection & Annotation:** Public datasets rarely cover regional bird species accurately, so we curated and collected images matching our local bird species and manually annotated them (`320` images, `355` bounding boxes across 8 species using Label Studio).
2. **High Accuracy on a Small & Imbalanced Dataset:** With only `320` labeled images and severe class imbalance (from `72` `kingfisher` boxes down to `11` `lesser_coucal` boxes), standard training under-fits rare species. We addressed this with:
   - **Stratified 80/20 splitting** grouped by each image's rarest class so every species appears in both `train` and `val`.
   - **Train-only minority oversampling (`albumentations`)** to balance underrepresented classes up toward `45` boxes without leaking into validation.
   - **High-resolution multi-scale training** (`imgsz=800`, `multi_scale=0.2`, `epochs=150`, `patience=35`, cosine LR, `dropout=0.1`, `mixup=0.15`, `mosaic=1.0`, `erasing=0.2`).
3. **Deployment & Runtime Benchmarking:** Evaluate real-world inference speed (**FPS** and **ms latency**) and detection consistency on `video/kingfisher.mp4` (`211` frames at `800x800`) across both **Apple Silicon (Mac)** and **NVIDIA GPU (Google Colab T4)**.

---

## Inference Benchmarks (`kingfisher.mp4`, 211 frames @ 800×800)

### Apple Silicon Mac (Apple M4)

| Model | Runtime / Device | Frames | Detections | Mean (ms) | P50 (ms) | P95 (ms) | Inf FPS | E2E FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `best.mlpackage` | **CoreML (FP16)** | 211 | 213 | **13.98** | **13.85** | **14.86** | **71.52** | **26.65** |
| `best.pt` | PyTorch (`mps`, FP32) | 211 | 222 | 15.85 | 14.06 | 24.14 | 63.10 | 24.68 |
| `best.onnx` | ONNX Runtime (`cpu`, FP32) | 211 | 222 | 25.26 | 25.20 | 26.27 | 39.58 | 20.26 |

### Google Colab GPU (NVIDIA Tesla T4)

| Runtime | Model | Frames | Detections | Mean (ms) | P50 (ms) | P95 (ms) | Inf FPS | E2E FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **TensorRT FP16** | `best_fp16.engine` | 211 | 224 | **12.47** | **11.17** | **18.84** | **80.16** | **21.77** |
| TensorRT FP32 | `best_fp32.engine` | 211 | 225 | 15.89 | 14.88 | 22.76 | 62.93 | 21.42 |
| ONNX Runtime (CUDA) | `best.onnx` | 211 | 225 | 19.42 | 19.33 | 22.26 | 51.50 | 21.09 |
| PyTorch FP32 (CUDA) | `best.pt` | 211 | 227 | 23.23 | 21.90 | 33.65 | 43.05 | 19.16 |
| PyTorch FP16 (CUDA) | `best.pt` (`quantize=16`) | 211 | 227 | 24.78 | 23.63 | 33.12 | 40.36 | 18.17 |

![Colab GPU Inference Benchmark](benchmarks/benchmark_chart.png)

### Key Benchmark Takeaways
- **TensorRT FP16 (`80.16 FPS`)** is the fastest overall runtime on Tesla T4 — **1.86× faster** than PyTorch CUDA FP32 (`43.05 FPS`) and **1.56× faster** than ONNX Runtime CUDA (`51.50 FPS`).
- **CoreML FP16 (`71.52 FPS`)** is the fastest runtime on Apple M4, delivering both higher throughput and tighter P95 tail latency (`14.86 ms` vs `24.14 ms` on PyTorch MPS).

---

## Model Accuracy & Training Evaluation

Validation metrics from the YOLO26n training run:

| Metric | Score |
|---|---|
| **mAP@50** | **0.8461** |
| **mAP@50-95** | **0.6003** |
| **Precision** | **0.8804** |
| **Recall** | **0.7650** |
| **Peak F1** | **81.0%** (at conf `0.543`) |

### Per-Class AP@50

| Species | AP@50 |
|---|---:|
| `kingfisher` | 0.985 |
| `oriental_magpie_robin` | 0.942 |
| `common_myna` | 0.918 |
| `white_cheeked_barbet` | 0.889 |
| `sunbird` | 0.881 |
| `greater_racket_tailed_drongo` | 0.851 |
| `red_whiskered_bulbul` | 0.804 |
| `lesser_coucal` | 0.505 |

### Training & Evaluation Plots

![Training Losses and Metrics](benchmarks/results.svg)

![Normalized Confusion Matrix](benchmarks/confusion_matrix_normalized.svg)

<p align="center">
  <img src="benchmarks/BoxPR_curve.svg" width="48%" />
  <img src="benchmarks/BoxF1_curve.svg" width="48%" />
</p>

<p align="center">
  <img src="benchmarks/BoxP_curve.svg" width="48%" />
  <img src="benchmarks/BoxR_curve.svg" width="48%" />
</p>
---

## Running Training, Export & Benchmarks

### 1. Train on Google Colab
Open [train_yolo26n_birds.ipynb](train_yolo26n_birds.ipynb) in Google Colab (T4 GPU), upload `/content/birds_annotted.zip`, and run all cells.

### 2. Local Setup & Mac Benchmarking (Python 3.12)
```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r inference/requirements.txt

# Convert best.pt -> ONNX and CoreML (FP16 for Apple Neural Engine)
python inference/convert_to_onnx.py --verify
python inference/convert_to_coreml.py --half --verify

# Benchmark best.pt, best.onnx, and best.mlpackage on video/kingfisher.mp4
python inference/test_video.py
```

### 3. Colab GPU & TensorRT Benchmarking
Open [inference/benchmark_colab_tensorrt.ipynb](inference/benchmark_colab_tensorrt.ipynb) in Google Colab (T4/L4/A100 GPU), upload `best.pt` and `kingfisher.mp4`, and run all cells.
