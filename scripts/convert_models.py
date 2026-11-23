"""Builds the reduced-precision model variants of Experiment 3 (Phase 10).

    third_party\\pytools\\Scripts\\python scripts\\convert_models.py [--models DIR]

For Depth Anything V2-S (metric indoor) and SuperPoint it writes, next to the
FP32 originals in models/:
  *_fp16.onnx  weights and activations in float16, float32 inputs and outputs
               (ONNX Runtime's float16 converter, keep_io_types), for the GPU;
  *_int8.onnx  dynamic INT8 quantization of the weights (ONNX Runtime
               quantize_dynamic: MatMul/Conv become MatMulInteger/ConvInteger,
               activations quantized per call), for the CPU.
The tools come from a separate virtual environment (third_party/pytools, see
README) so that the system Python stays untouched. Existing outputs are kept.
"""
import argparse
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16

MODELS = ["depth_anything_v2_vits_indoor_dynamic.onnx", "superpoint.onnx"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=Path(__file__).resolve().parent.parent / "models", type=Path)
    args = parser.parse_args()
    for name in MODELS:
        src = args.models / name
        fp16 = src.with_name(src.stem + "_fp16.onnx")
        int8 = src.with_name(src.stem + "_int8.onnx")
        if not fp16.exists():
            model = onnx.load(str(src))
            # onnxconverter-common's converter left Cast nodes typed float32 with
            # float16 outputs here (an invalid graph); ONNX Runtime's fork does not.
            converted = convert_float_to_float16(model, keep_io_types=True)
            onnx.save(converted, str(fp16))
        if not int8.exists():
            quantize_dynamic(str(src), str(int8), weight_type=QuantType.QInt8)
        for path in (src, fp16, int8):
            print(f"{path.name:52s} {path.stat().st_size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
