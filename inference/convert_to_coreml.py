"""Convert a trained YOLO PyTorch model (best.pt) to Apple CoreML (.mlpackage).

Run from the project root or the inference/ directory:
    python inference/convert_to_coreml.py
    python inference/convert_to_coreml.py --imgsz 800 --half --verify
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT_DIR / "models" / "best.pt"
DEFAULT_OUT_DIR = ROOT_DIR / "models"


def dir_or_file_size_mb(path: Path) -> float:
    """Return total size in MB for a file or directory package (.mlpackage)."""
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert YOLO best.pt to CoreML (.mlpackage)")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to PyTorch weights (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory to place the exported .mlpackage (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Model input image size; keep 800 to match best.onnx (default: 800)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export CoreML weights in FP16 half precision",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Apply INT8 weight quantization",
    )
    parser.add_argument(
        "--nms",
        action="store_true",
        help="Embed NMS inside the CoreML model (useful for Xcode/iOS Vision)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a dummy inference pass on the exported .mlpackage to verify it loads",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights_path = args.weights.resolve()
    out_dir = args.out_dir.resolve()

    if not weights_path.exists():
        print(f"[ERROR] Weights not found: {weights_path}", file=sys.stderr)
        return 1

    try:
        import coremltools  # noqa: F401
    except ImportError:
        print(
            "[ERROR] 'coremltools' is not installed.\n"
            'Install CoreML export dependencies with:\n  pip install "ultralytics[export-coreml]"',
            file=sys.stderr,
        )
        return 1

    try:
        from coremltools import libmilstoragepython  # noqa: F401
    except ImportError:
        print(
            f"[ERROR] coremltools native macOS binaries (libmilstoragepython / BlobWriter) "
            f"failed to load on Python {sys.version_info.major}.{sys.version_info.minor}.\n"
            "coremltools does not ship macOS binary wheels for Python 3.14+.\n"
            "Please recreate your virtual environment with Python 3.12 (or 3.11):\n"
            "  deactivate\n"
            "  rm -rf env\n"
            "  uv venv --python 3.12 .venv\n"
            "  source .venv/bin/activate\n"
            "  uv pip install -r inference/requirements.txt",
            file=sys.stderr,
        )
        return 1

    print(
        f"Exporting to CoreML (imgsz={args.imgsz}, half={args.half}, "
        f"int8={args.int8}, nms={args.nms if args.nms else None})..."
    )
    export_kwargs = {
        "format": "coreml",
        "imgsz": args.imgsz,
    }
    if args.half:
        export_kwargs["half"] = True
    if args.int8:
        export_kwargs["int8"] = True
    # Only pass nms=True when requested; passing nms=False flips model.end2end=True in Ultralytics
    if args.nms:
        export_kwargs["nms"] = True

    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir == weights_path.parent:
        model = YOLO(str(weights_path))
        target_path = Path(model.export(**export_kwargs)).resolve()
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_weights = Path(tmpdir) / weights_path.name
            shutil.copy2(weights_path, tmp_weights)
            model = YOLO(str(tmp_weights))
            exported_path = Path(model.export(**export_kwargs)).resolve()
            target_path = out_dir / exported_path.name
            if target_path.exists():
                if target_path.is_dir():
                    shutil.rmtree(target_path)
                else:
                    target_path.unlink()
            shutil.move(str(exported_path), str(target_path))

    print(f"\nCoreML model saved to: {target_path}")
    print("\n--- Model Size Comparison ---")
    for candidate in (
        out_dir / "best.pt",
        out_dir / "best.onnx",
        target_path,
    ):
        if candidate.exists():
            print(f"  {candidate.name:<18} {dir_or_file_size_mb(candidate):>6.2f} MB")

    if args.verify:
        if sys.platform != "darwin":
            print("\n[INFO] Skipping CoreML runtime verification (only supported on macOS).")
        else:
            print("\nVerifying CoreML inference on a dummy frame...")
            coreml_model = YOLO(str(target_path), task="detect")
            dummy_frame = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
            results = coreml_model.predict(dummy_frame, imgsz=args.imgsz, verbose=False)
            print(f"Verification passed (output boxes: {len(results[0].boxes)}).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
