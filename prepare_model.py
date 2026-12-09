"""Export the pinned Hugging Face rnnt branch with its official exporter."""

import logging
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import onnx
import torch
from gigaam.vad_utils import GigaAMVAD
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from onnxruntime.transformers.float16 import convert_float_to_float16
from safetensors.torch import load_file
from transformers import AutoModel

REPO = "ai-sage/GigaAM-Multilingual-v2"
# Immutable commit of revision `rnnt` (including its trust_remote_code source).
REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"


FP16_DIR = Path("/models/gigaam-multilingual-v2-rnnt-fp16")
MODEL_DIRS = {
    "fp16": FP16_DIR,
    "int8": Path("/models/gigaam-multilingual-v2-rnnt-int8-a4"),
    "mixed-attn8": Path("/models/gigaam-multilingual-v2-rnnt-mixed-attn8"),
}
REQUIRED = (
    "rnnt.yaml", "rnnt_encoder.onnx", "rnnt_advance.onnx",
    "rnnt_e2e_tokenizer.model", "vad.yaml", "vad.onnx",
)


def prepared(directory):
    marker = directory / "revision"
    return (
        marker.is_file() and marker.read_text().strip() == REVISION
        and all((directory / name).is_file() for name in REQUIRED)
    )


def quantize_encoder(encoder, precision):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    model = onnx.load(encoder)
    stages = [(8, [])]
    if precision == "mixed-attn8":
        names = {node.name for node in model.graph.node if node.op_type == "MatMul"}
        # Preserve INT8 for attention, language conditioning and transitions
        # outside the encoder blocks. Use INT4 for the remaining constant weights.
        keep_int8 = {
            name for name in names
            if "/self_attn/" in name or "/language_fusion/" in name
            or not name.startswith("/encoders.") or "/layers." not in name
        }
        stages = [(8, sorted(names - keep_int8)), (4, sorted(keep_int8))]

    for bits, exclude in stages:
        # QOperator consumes packed weights directly. Level 4 also permits
        # WebGPU's packed integer compute path (DP4A).
        quantizer = MatMulNBitsQuantizer(
            model, bits=bits, block_size=32, is_symmetric=True, accuracy_level=4,
            op_types_to_quantize=("MatMul",), nodes_to_exclude=exclude,
        )
        quantizer.process()
        model = quantizer.model.model
        del quantizer

    counts = Counter(
        next(attr.i for attr in node.attribute if attr.name == "bits")
        for node in model.graph.node if node.op_type == "MatMulNBits"
    )
    if not counts or (precision == "mixed-attn8" and counts != {8: 87, 4: 150}):
        raise RuntimeError(f"Unexpected {precision} encoder MatMulNBits counts: {dict(counts)}")
    onnx.save(model, encoder)
    del model
    onnx.checker.check_model(encoder)
    (encoder.parent / "encoder_precision").write_text(precision + "\n")
    print("Quantized encoder MatMul nodes: " + ", ".join(
        f"{count} INT{bits}" for bits, count in sorted(counts.items(), reverse=True)
    ))


def export_fp16(export):
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    snapshot = Path(snapshot_download(
        REPO, revision=REVISION,
        allow_patterns=["*.json", "*.py", "*.model", "*.safetensors"],
    ))
    model = AutoModel.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
    # Avoid exporting or decoding the parallel raw (unpunctuated) head.
    del model.model.heads["raw"]
    del model.model.decodings["raw"]
    del model.model.cfg.heads["raw"]
    del model.model.cfg.decodings["raw"]
    # The pinned CPU exporter cannot trace Zapformer in FP16 directly.
    model.to_onnx(str(export), dtype=torch.float32, streaming=False)
    del model
    encoder = export / "rnnt_encoder.onnx"
    graph = convert_float_to_float16(str(encoder), keep_io_types=["head_outputs"])
    onnx.save(graph, encoder)
    del graph
    onnx.checker.check_model(encoder)
    # The HF exporter spills large FP32 tensors into rnnt_encoder_*
    # sidecars. The converted model embeds its weights; drop old sidecars.
    metadata = onnx.load(encoder, load_external_data=False)
    if not any(w.external_data for w in metadata.graph.initializer):
        for sidecar in export.glob("rnnt_encoder_*"):
            sidecar.unlink()
    del metadata

    vad_cfg = OmegaConf.to_container(OmegaConf.load(snapshot / "vad_config.json"))
    vad = GigaAMVAD(vad_cfg).eval()
    vad.load_state_dict(load_file(snapshot / "vad.safetensors"))
    vad.to_onnx(export)
    (export / "revision").write_text(REVISION + "\n")


def main():
    precision = os.getenv("MODEL_PRECISION", "mixed-attn8")
    if precision not in MODEL_DIRS:
        raise SystemExit(f"MODEL_PRECISION must be one of: {', '.join(MODEL_DIRS)}")
    output = Path(os.getenv("MODEL_DIR", MODEL_DIRS[precision]))
    if output.exists():
        marker = output / "encoder_precision"
        existing_precision = marker.read_text().strip() if marker.is_file() else "fp16"
        if prepared(output) and existing_precision == precision:
            print(f"Model already prepared: {output}")
            return
        raise SystemExit(f"Unexpected model directory {output}; move it aside before exporting")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        export = Path(tmp) / "export"
        export.mkdir()
        if precision != "fp16" and prepared(FP16_DIR) and not (FP16_DIR / "encoder_precision").exists():
            print(f"Reusing pinned FP16 export: {FP16_DIR}")
            for name in (*REQUIRED, "revision"):
                shutil.copyfile(FP16_DIR / name, export / name)
        else:
            export_fp16(export)
        if precision != "fp16":
            quantize_encoder(export / "rnnt_encoder.onnx", precision)
        export.rename(output)


if __name__ == "__main__":
    main()
