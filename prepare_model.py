"""Export the pinned Hugging Face rnnt branch with its official exporter."""

import os
import tempfile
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


def main():
    output = Path(os.environ.get("MODEL_DIR", "/models/gigaam-multilingual-v2-rnnt-fp16"))
    required = (
        "rnnt.yaml", "rnnt_encoder.onnx", "rnnt_advance.onnx",
        "rnnt_e2e_tokenizer.model", "vad.yaml", "vad.onnx",
    )
    if output.exists():
        if (output / "revision").is_file() and all(
            (output / name).is_file() for name in required
        ) and (output / "revision").read_text().strip() == REVISION:
            print(f"Model already prepared: {output}")
            return
        raise SystemExit(f"Unexpected model directory {output}; move it aside before exporting")

    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    snapshot = Path(snapshot_download(
        REPO, revision=REVISION,
        allow_patterns=["*.json", "*.py", "*.model", "*.safetensors"],
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        export = Path(tmp) / "export"
        export.mkdir()
        model = AutoModel.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
        # Avoid exporting or decoding the parallel raw (unpunctuated) head.
        del model.model.heads["raw"]
        del model.model.decodings["raw"]
        del model.model.cfg.heads["raw"]
        del model.model.cfg.decodings["raw"]
        # The pinned HF exporter fails when tracing Zapformer directly in
        # FP16 on CPU (its convolution mean promotes a half input to float).
        # Export the official graph first, then lower the encoder to FP16.
        model.to_onnx(str(export), dtype=torch.float32, streaming=False)
        del model
        encoder = export / "rnnt_encoder.onnx"
        graph = convert_float_to_float16(str(encoder), keep_io_types=["head_outputs"])
        onnx.save(graph, encoder)
        onnx.checker.check_model(encoder)
        del graph
        # The HF exporter spills large FP32 tensors into rnnt_encoder_*
        # sidecars. The converted model embeds its weights; drop old sidecars.
        metadata = onnx.load(encoder, load_external_data=False)
        if not any(w.external_data for w in metadata.graph.initializer):
            for sidecar in export.glob("rnnt_encoder_*"):
                sidecar.unlink()

        vad_cfg = OmegaConf.to_container(OmegaConf.load(snapshot / "vad_config.json"))
        vad = GigaAMVAD(vad_cfg).eval()
        vad.load_state_dict(load_file(snapshot / "vad.safetensors"))
        vad.to_onnx(export)
        (export / "revision").write_text(REVISION + "\n")
        export.rename(output)


if __name__ == "__main__":
    main()
