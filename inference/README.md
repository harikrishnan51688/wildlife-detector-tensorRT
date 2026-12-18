# Bird Detection Video Inference & Model Benchmarking

Scripts in this folder convert `models/best.pt` to Apple CoreML (`.mlpackage`) and benchmark **`best.pt`**, **`best.onnx`**, and **`best.mlpackage`** on `video/kingfisher.mp4` with per-frame and aggregate **FPS** and **latency (ms)**.

## 1. Setup (macOS Apple Silicon)

Use **Python 3.12** (recommended for full `coremltools` + `torch` + `onnxruntime` wheel compatibility):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r inference/requirements.txt
```

Or with standard `python3.12 -m venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r inference/requirements.txt
```

## 2. Convert `models/best.pt` to ONNX and CoreML

Export `models/best.onnx` at `imgsz=800` (static `1x3x800x800`, FP32, simplified):

```bash
python inference/convert_to_onnx.py --verify
```

Export `models/best.mlpackage` at `imgsz=800` (matching `models/best.onnx` for a fair benchmark):

```bash
python inference/convert_to_coreml.py --verify
```

Optional FP16 CoreML export:

```bash
python inference/convert_to_coreml.py --half --verify
```

## 3. Run Video Inference & Benchmark (`best.pt`, `best.onnx`, `best.mlpackage`)

Auto-discovers all models present in `models/` and runs them on `video/kingfisher.mp4`, saving annotated videos and `benchmark_results.json` to `inference/outputs/`:

```bash
python inference/test_video.py
```

### Useful Options

- Show live preview window (press `q` to stop early):
  ```bash
  python inference/test_video.py --models models/best.pt --show
  ```
- Benchmark a specific subset of models or force CPU on PyTorch:
  ```bash
  python inference/test_video.py --models models/best.pt --device cpu
  python inference/test_video.py --models models/best.pt models/best.onnx models/best.mlpackage
  ```
- Benchmark speed only (without writing output `.mp4` files):
  ```bash
  python inference/test_video.py --no-save
  ```

## 4. Google Colab GPU & TensorRT Benchmark

To benchmark `best.pt` (FP32/FP16), `best.onnx` (CUDA), and TensorRT (`best_fp32.engine` & `best_fp16.engine`) on an NVIDIA GPU in Google Colab, open [`inference/benchmark_colab_tensorrt.ipynb`](benchmark_colab_tensorrt.ipynb) in Colab with a GPU runtime (T4/L4/A100), upload `models/best.pt` and `video/kingfisher.mp4` to `/content/`, and run all cells.
