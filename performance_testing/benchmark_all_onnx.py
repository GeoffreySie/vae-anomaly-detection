import argparse
import os
import sys

import onnxruntime as ort

# Move to root of the project
_REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, _REPO_ROOT)

from utils.onnx_utils import onnx_benchmark_latency

IMG_SIZE    = 224
IN_CHANNELS = 3

CONFIGS = {
    "VAE-Res / Hazelnut":  "weights_hazelnut_onnx/vae",
    "VAE-Res / PCB": "weights_pcb_onnx/vae",
    "ViT-VAE / Hazelnut":  "weights_hazelnut_onnx/vit_vae",
    "ViT-VAE / PCB": "weights_pcb_onnx/vit_vae",
}

VARIANTS = [
    ("base/model.onnx", "Base (ONNX)"),
    ("quantized/dynamic_int8.onnx", "Dynamic INT8"),
    ("quantized/static_int8.onnx", "Static INT8"),
    ("pruned/model_pruned.onnx", "Pruned"),
    ("pruned_quantized/pruned_dynamic_int8.onnx", "Pruned + Quantized"),
    ("distilled/student.onnx",  "KD"),
]

# Helpers
def _make_session(onnx_path: str) -> ort.InferenceSession:
    """Create a CPU-only ORT session (safe on Raspberry Pi)."""
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        onnx_path,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _benchmark_one(onnx_path, args):
    """Measure latency for a single ONNX file. Returns a dict of results."""
    sess       = _make_session(onnx_path)
    input_name = sess.get_inputs()[0].name
    latency    = onnx_benchmark_latency(
        sess, input_name, IMG_SIZE, IN_CHANNELS,
        num_runs=args.num_runs, warmup=args.warmup,
    )
    return {
        "mean_ms": round(latency["mean_ms"], 2),
        "std_ms":  round(latency["std_ms"], 2),
    }

def parse_args():
    p = argparse.ArgumentParser(description="Benchmark latency of all ONNX model variants.")
    p.add_argument("--num_runs", type=int, default=50,
                   help="Number of timed inference runs per model (default 50).")
    p.add_argument("--warmup",   type=int, default=10,
                   help="Warmup runs before timing (default 10).")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []

    for key, onnx_dir in CONFIGS.items():
        abs_onnx_dir = os.path.join(_REPO_ROOT, onnx_dir)

        for rel_path, variant_name in VARIANTS:
            onnx_path = os.path.join(abs_onnx_dir, rel_path)
            if not os.path.isfile(onnx_path):
                continue  # variant not generated yet

            print(f"\n{key} | {variant_name}")
            print(f"  {onnx_path}")
            try:
                metrics = _benchmark_one(onnx_path, args)
            except Exception as exc:
                print(f"  ERROR: {exc}")
                continue
            print(f"  Latency : {metrics['mean_ms']:>12.2f} ms  ±{metrics['std_ms']:.2f}")

            rows.append({
                "Model":    key,
                "Variant":  variant_name,
                "Mean_ms":  metrics["mean_ms"],
                "Std_ms":   metrics["std_ms"],
            })

    # Summary table
    print(f"{'Model':<24} {'Variant':<22} {'ms (mean)':>10} {'ms (std)':>6}")
    for r in rows:
        print(f"{r['Model']:<24} {r['Variant']:<22} "
              f"{r['Mean_ms']:>10.2f} {r['Std_ms']:>6.2f}")
    print("\n")

if __name__ == "__main__":
    main()
