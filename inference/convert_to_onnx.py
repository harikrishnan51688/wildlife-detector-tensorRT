"""Convert a trained YOLO PyTorch model (best.pt) to ONNX (best.onnx).

Uses the recommended export options for YOLO26n (`imgsz=800`, `simplify=True`,
`dynamic=False`, `half=False`, and `nms` omitted so `model.end2end` is preserved).

Run from the project root or the inference/ directory:
    python inference/convert_to_onnx.py --verify
    python inference/convert_to_onnx.py --imgsz 800 --dynamic --verify
"""

import argparse
import importlib.util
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
    """Return total size in MB for a file or directory package."""
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert YOLO best.pt to ONNX (.onnx)")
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
        help=f"Directory to place the exported .onnx file (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Model input image size (default: 800)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=None,
        help="ONNX opset version (default: auto-selected by Ultralytics)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic batch/height/width axes (default: static 1x3xHxW for faster CPU inference)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 weights (recommended only for GPU ONNX Runtime, not CPU)",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable onnxslim graph simplification",
    )
    parser.add_argument(
        "--nms",
        action="store_true",
        help="Embed NMS inside the ONNX graph",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify the exported .onnx with ONNX Runtime and Ultralytics dummy inference",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    weights_path = args.weights.resolve()
    out_dir = args.out_dir.resolve()

    if not weights_path.exists():
        print(f"[ERROR] Weights not found: {weights_path}", file=sys.stderr)
        return 1

    if importlib.util.find_spec("onnx") is None:
        print(
            "[ERROR] 'onnx' is not installed.\n"
            "Install ONNX export dependencies with:\n"
            '  pip install "onnx>=1.12.0,<2.0.0" "onnxslim>=0.1.82" onnxruntime',
            file=sys.stderr,
        )
        return 1

    simplify = not args.no_simplify
    if simplify and importlib.util.find_spec("onnxslim") is None:
        print(
            "[WARN] 'onnxslim' is not installed; disabling graph simplification (simplify=False).\n"
            "To enable simplification, install it with: pip install 'onnxslim>=0.1.82'"
        )
        simplify = False

    export_kwargs = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "simplify": simplify,
        "dynamic": args.dynamic,
    }
    if args.half:
        export_kwargs["half"] = True
    if args.opset is not None:
        export_kwargs["opset"] = args.opset
    # Only pass nms=True when requested; passing nms=False flips model.end2end=True in Ultralytics
    if args.nms:
        export_kwargs["nms"] = True

    print(
        f"Exporting to ONNX (imgsz={args.imgsz}, simplify={simplify}, "
        f"dynamic={args.dynamic}, half={args.half}, opset={args.opset}, "
        f"nms={args.nms if args.nms else None})..."
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir == weights_path.parent:
        model = YOLO(str(weights_path))
        target_path = Path(model.export(**export_kwargs)).resolve()
    else:
        # Export inside a temp dir so existing files in weights_path.parent are not overwritten
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_weights = Path(tmpdir) / weights_path.name
            shutil.copy2(weights_path, tmp_weights)
            model = YOLO(str(tmp_weights))
            exported_path = Path(model.export(**export_kwargs)).resolve()
            target_path = out_dir / exported_path.name
            if target_path.exists():
                target_path.unlink()
            shutil.move(str(exported_path), str(target_path))

    print(f"\nONNX model saved to: {target_path}")
    print("\n--- Model Size Comparison ---")
    for candidate in (
        out_dir / "best.pt",
        target_path,
        out_dir / "best.mlpackage",
    ):
        if candidate.exists():
            print(f"  {candidate.name:<18} {dir_or_file_size_mb(candidate):>6.2f} MB")

    if args.verify:
        import onnxruntime as ort

        print("\nVerifying ONNX graph & inference...")
        sess = ort.InferenceSession(str(target_path), providers=["CPUExecutionProvider"])
        inputs_info = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
        outputs_info = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
        print(f"  ONNX inputs : {inputs_info}")
        print(f"  ONNX outputs: {outputs_info}")

        onnx_model = YOLO(str(target_path), task="detect")
        dummy_frame = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
        results = onnx_model.predict(dummy_frame, imgsz=args.imgsz, verbose=False)
        print(f"Verification passed (output boxes: {len(results[0].boxes)}).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
