#!/usr/bin/env python3
"""Create a host-specific CPU bundle without touching the source model."""

import argparse
import shutil
import tempfile
from pathlib import Path

import onnxruntime as ort

REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
FILES = ("revision", "encoder_precision", "rnnt.yaml", "rnnt_advance.onnx",
         "rnnt_e2e_tokenizer.model", "vad.yaml", "vad.onnx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if ort.__version__ != "1.32.0":
        parser.error("preparation requires ONNX Runtime 1.32.0")
    if (args.source / "revision").read_text().strip() != REVISION or (
        args.source / "encoder_precision"
    ).read_text().strip() != "mixed-attn8":
        parser.error("expected the pinned mixed-attn8 bundle")
    encoder = "rnnt_encoder.onnx"
    if args.output.exists():
        marker = args.output / "cpu_optimized"
        if (marker.is_file() and marker.read_text() == "onnxruntime=1.32.0\n"
                and (args.output / "revision").read_text().strip() == REVISION
                and (args.output / "encoder_precision").read_text().strip() == "mixed-attn8"
                and all((args.output / name).is_file() for name in (*FILES, encoder, "encoder.data"))):
            print(f"Native model already prepared: {args.output}")
            return
        parser.error("output already exists and is not a prepared CPU bundle; move it aside")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".prepare-native-") as scratch:
        staging = Path(scratch) / "bundle"
        staging.mkdir()
        for name in FILES:
            shutil.copyfile(args.source / name, staging / name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.inter_op_num_threads = 1
        opts.optimized_model_filepath = str(staging / encoder)
        opts.add_session_config_entry("session.optimized_model_external_initializers_file_name", "encoder.data")
        opts.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
        ort.InferenceSession(str(args.source / encoder), opts, providers=["CPUExecutionProvider"])
        (staging / "cpu_optimized").write_text("onnxruntime=1.32.0\n")
        staging.rename(args.output)
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()
