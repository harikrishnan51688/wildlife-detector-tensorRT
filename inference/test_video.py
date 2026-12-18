"""Test and benchmark YOLO models (best.pt, best.onnx, best.mlpackage) on video.

Displays per-frame and aggregate FPS and latency (ms), draws bounding boxes and a
live HUD on the video, saves annotated outputs to inference/outputs/, and prints
a side-by-side benchmark table across all selected models.

Examples:
    # Benchmark all available models in models/ on video/kingfisher.mp4
    python inference/test_video.py

    # Test a single model with live preview window
    python inference/test_video.py --models models/best.pt --show

    # Benchmark specific models and save JSON report
    python inference/test_video.py --models models/best.pt models/best.onnx models/best.mlpackage
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT_DIR / "video" / "kingfisher.mp4"
DEFAULT_MODELS_DIR = ROOT_DIR / "models"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def default_device_for_model(model_path: Path, requested_device: str | None) -> str | None:
    """Choose the appropriate runtime device for each model format."""
    suffix = model_path.suffix.lower()
    if suffix == ".pt":
        if requested_device:
            return requested_device
        if torch.cuda.is_available():
            return "0"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if suffix == ".onnx":
        # ONNX Runtime on macOS uses CPUExecutionProvider unless CoreML EP is configured
        return requested_device if requested_device in ("cpu", "0") else "cpu"
    # CoreML (.mlpackage) manages ANE/GPU/CPU scheduling natively on macOS
    return None


def discover_models(models_arg: list[str] | None, models_dir: Path) -> list[Path]:
    """Resolve user-provided model paths or auto-discover models in models/."""
    if models_arg and models_arg != ["all"]:
        resolved = [Path(m).expanduser().resolve() for m in models_arg]
        missing = [p for p in resolved if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Model(s) not found: {', '.join(map(str, missing))}")
        return resolved

    candidates = [
        models_dir / "best.pt",
        models_dir / "best.onnx",
        models_dir / "best.mlpackage",
    ]
    found = [p for p in candidates if p.exists()]
    if not found:
        raise FileNotFoundError(
            f"No models found in {models_dir}. Expected best.pt, best.onnx, or best.mlpackage."
        )
    return found


def draw_hud(
    frame: np.ndarray,
    model_label: str,
    inf_ms: float,
    inst_fps: float,
    num_dets: int,
    frame_idx: int,
    total_frames: int,
) -> np.ndarray:
    """Draw a readable FPS, latency, and detection count overlay onto the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (430, 122), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    lines = [
        f"Model   : {model_label}",
        f"Latency : {inf_ms:6.2f} ms  |  FPS: {inst_fps:5.1f}",
        f"Birds   : {num_dets:<3d}       |  Frame: {frame_idx}/{total_frames or '?'}",
    ]
    y = 40
    for text in lines:
        cv2.putText(
            frame,
            text,
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 140),
            2,
            cv2.LINE_AA,
        )
        y += 30
    return frame


def benchmark_model_on_video(
    model_path: Path,
    video_path: Path,
    output_dir: Path,
    imgsz: int,
    conf: float,
    iou: float,
    warmup: int,
    max_frames: int | None,
    requested_device: str | None,
    save_video: bool,
    show_window: bool,
) -> dict:
    """Run inference over a video for a single model and return latency/FPS metrics."""
    if model_path.suffix.lower() == ".mlpackage" and sys.platform != "darwin":
        raise RuntimeError(f"CoreML inference ({model_path.name}) is only supported on macOS.")

    device = default_device_for_model(model_path, requested_device)
    model_label = f"{model_path.name} ({device or 'CoreML'})"
    print(f"\n=== Running {model_label} on {video_path.name} ===")

    model = YOLO(str(model_path), task="detect")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total_frames = min(total_frames, max_frames) if total_frames > 0 else max_frames

    writer = None
    out_video_path = None
    if save_video:
        output_dir.mkdir(parents=True, exist_ok=True)
        tag = model_path.suffix.lstrip(".")
        out_video_path = output_dir / f"{video_path.stem}_{tag}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, src_fps, (width, height))

    predict_kwargs = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "verbose": False,
    }
    if device is not None:
        predict_kwargs["device"] = device

    # Warmup passes on dummy array so first-frame compilation doesn't skew latency
    if warmup > 0:
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(warmup):
            model.predict(dummy, **predict_kwargs)

    inf_latencies_ms: list[float] = []
    e2e_latencies_ms: list[float] = []
    total_detections = 0
    detected_classes: dict[str, int] = {}
    frame_idx = 0

    try:
        while True:
            t_e2e_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                frame_idx -= 1
                break

            t_inf_start = time.perf_counter()
            results = model.predict(frame, **predict_kwargs)
            if device == "mps":
                torch.mps.synchronize()
            elif device and device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_inf_end = time.perf_counter()

            inf_ms = (t_inf_end - t_inf_start) * 1000.0
            inf_latencies_ms.append(inf_ms)
            inst_fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0

            res = results[0]
            boxes = res.boxes
            num_dets = len(boxes) if boxes is not None else 0
            total_detections += num_dets
            if boxes is not None and len(boxes) > 0:
                for cls_idx in boxes.cls.tolist():
                    cname = res.names[int(cls_idx)]
                    detected_classes[cname] = detected_classes.get(cname, 0) + 1

            annotated = res.plot()
            draw_hud(annotated, model_label, inf_ms, inst_fps, num_dets, frame_idx, total_frames)

            if writer is not None:
                writer.write(annotated)

            if show_window:
                cv2.imshow(f"Bird Detection - {model_label}", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Stopped early via 'q' key.")
                    break

            t_e2e_end = time.perf_counter()
            e2e_latencies_ms.append((t_e2e_end - t_e2e_start) * 1000.0)

            if frame_idx % 30 == 0:
                avg_ms = float(np.mean(inf_latencies_ms))
                print(
                    f"  Frame {frame_idx}/{total_frames or '?'} | "
                    f"Avg Inf: {avg_ms:.2f} ms ({1000.0 / avg_ms:.1f} FPS)"
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    if not inf_latencies_ms:
        raise RuntimeError(f"No frames processed from video: {video_path}")

    inf_arr = np.array(inf_latencies_ms, dtype=np.float64)
    e2e_arr = np.array(e2e_latencies_ms, dtype=np.float64)

    mean_inf_ms = float(np.mean(inf_arr))
    p50_inf_ms = float(np.percentile(inf_arr, 50))
    p95_inf_ms = float(np.percentile(inf_arr, 95))
    min_inf_ms = float(np.min(inf_arr))
    max_inf_ms = float(np.max(inf_arr))
    inf_fps = 1000.0 / mean_inf_ms

    mean_e2e_ms = float(np.mean(e2e_arr))
    e2e_fps = 1000.0 / mean_e2e_ms

    print(
        f"Done ({frame_idx} frames) -> "
        f"Mean Inf Latency: {mean_inf_ms:.2f} ms | "
        f"P95: {p95_inf_ms:.2f} ms | "
        f"Inference FPS: {inf_fps:.2f} | "
        f"End-to-End FPS: {e2e_fps:.2f}"
    )
    if out_video_path:
        print(f"Saved annotated video: {out_video_path}")
    if detected_classes:
        print(f"Detections by class: {detected_classes}")

    return {
        "model": model_path.name,
        "device": device or "CoreML",
        "frames": frame_idx,
        "total_detections": total_detections,
        "detected_classes": detected_classes,
        "mean_inf_ms": round(mean_inf_ms, 2),
        "p50_inf_ms": round(p50_inf_ms, 2),
        "p95_inf_ms": round(p95_inf_ms, 2),
        "min_inf_ms": round(min_inf_ms, 2),
        "max_inf_ms": round(max_inf_ms, 2),
        "inf_fps": round(inf_fps, 2),
        "mean_e2e_ms": round(mean_e2e_ms, 2),
        "e2e_fps": round(e2e_fps, 2),
        "output_video": str(out_video_path) if out_video_path else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test and benchmark YOLO models (.pt, .onnx, .mlpackage) on video"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=DEFAULT_VIDEO,
        help=f"Path to input video (default: {DEFAULT_VIDEO})",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model path(s) to run, or 'all' to benchmark all models in models/ (default: all)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Directory searched when --models is omitted (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for annotated videos and JSON summary (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Inference image size; keep 800 to match static best.onnx (default: 800)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup passes before timing (default: 5)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames to process",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override PyTorch/ONNX device (e.g., mps, cpu, 0)",
    )
    parser.add_argument("--show", action="store_true", help="Display live video window (press 'q' to quit)")
    parser.add_argument("--no-save", action="store_true", help="Skip saving annotated output video")
    return parser.parse_args()


def print_summary_table(results: list[dict]) -> None:
    print("\n" + "=" * 98)
    print("BENCHMARK SUMMARY")
    print("=" * 98)
    header = (
        f"{'Model':<18} {'Device':<8} {'Frames':>6} {'Dets':>6} "
        f"{'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} {'Inf FPS':>9} {'E2E FPS':>9}"
    )
    print(header)
    print("-" * 98)
    for r in results:
        print(
            f"{r['model']:<18} {r['device']:<8} {r['frames']:>6} {r['total_detections']:>6} "
            f"{r['mean_inf_ms']:>9.2f} {r['p50_inf_ms']:>9.2f} {r['p95_inf_ms']:>9.2f} "
            f"{r['inf_fps']:>9.2f} {r['e2e_fps']:>9.2f}"
        )
    print("=" * 98)


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}", file=sys.stderr)
        return 1

    try:
        model_paths = discover_models(args.models, args.models_dir.expanduser().resolve())
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    summary: list[dict] = []
    for model_path in model_paths:
        try:
            metrics = benchmark_model_on_video(
                model_path=model_path,
                video_path=video_path,
                output_dir=args.output_dir.expanduser().resolve(),
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                warmup=args.warmup,
                max_frames=args.max_frames,
                requested_device=args.device,
                save_video=not args.no_save,
                show_window=args.show,
            )
            summary.append(metrics)
        except Exception as exc:
            print(f"[ERROR] Failed running {model_path.name}: {exc}", file=sys.stderr)

    if not summary:
        return 1

    print_summary_table(summary)

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "benchmark_results.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved JSON benchmark report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
