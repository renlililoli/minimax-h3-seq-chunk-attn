"""Verify that this container executes an optimized CUDA INT8 path after ComfyUI setup."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, "/opt/ComfyUI")

    import comfy_aimdo.control

    if not comfy_aimdo.control.init(nvml_pressure=False):
        raise RuntimeError("AIMDO initialization failed")
    import torch

    import_module("comfy.quant_ops")  # Apply the actual application backend gates.
    ck = import_module("comfy_kitchen")

    if not torch.cuda.is_available():
        raise RuntimeError("Run this check with an NVIDIA GPU passed to the container")
    if torch.version.cuda != "13.0":
        raise RuntimeError(f"Expected PyTorch CUDA 13.0, found {torch.version.cuda}")
    with torch.inference_mode():
        x = torch.randn(128, 5376, device="cuda", dtype=torch.bfloat16)
        weight = torch.randint(-8, 8, (512, 5376), device="cuda", dtype=torch.int8)
        scale = torch.full((512,), 0.01, device="cuda", dtype=torch.float32)
        kwargs = dict(
            x=x,
            weight=weight,
            weight_scale=scale,
            bias=None,
            out_dtype=torch.bfloat16,
            convrot=True,
            convrot_groupsize=256,
            input_act=None,
        )
        selected = ck.registry.get_capable_backend("int8_linear", kwargs)
        if selected != "cuda":
            raise RuntimeError(
                f"Expected CUDA INT8 backend after ComfyUI initialization, got {selected}"
            )
        output = ck.int8_linear(**kwargs)
        torch.cuda.synchronize()
        if output.shape != (128, 512) or output.dtype != torch.bfloat16:
            raise RuntimeError("Unexpected INT8 operator output shape/dtype")
        if not bool(torch.isfinite(output).all()):
            raise RuntimeError("INT8 operator produced nonfinite output")
    attention_report = None
    if os.environ.get("SEQATTN_AUTO_NVFP4") == "1":
        from seqattn_core import (
            StreamingAttentionConfig,
            StreamingAttentionRunner,
            build_attention_plan,
        )
        from seqattn_core.streaming.sage3_backend import load_sage3

        plan = build_attention_plan(
            q_heads=2,
            kv_heads=2,
            head_dim=64,
            dtype=torch.bfloat16,
            device="cuda",
            max_q_tokens=128,
            max_kv_tokens=128,
            config=StreamingAttentionConfig(q_chunk_tokens=128, kv_chunk_tokens=128),
        )
        runner = StreamingAttentionRunner(plan)
        if torch.cuda.get_device_capability() == (12, 0) and runner.backend != "sage3":
            raise RuntimeError(f"Expected Sage3 NVFP4 as the SM120 default, got {runner.backend}")
        q = torch.randn(128, 2, 64, dtype=torch.bfloat16).pin_memory()
        bounds = torch.tensor([0, 128], dtype=torch.int32)
        result = runner(q, q, q, bounds, bounds)
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("NVFP4 attention produced nonfinite output")
        _, extension = load_sage3()
        attention_report = {
            "backend": runner.backend,
            "precision": "NVFP4",
            "lse_abi": extension.seqattn_lse_abi(),
            "finite": True,
        }
    report = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "comfy_kitchen": version("comfy-kitchen"),
        "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "selected_int8_backend": selected,
        "attention": attention_report,
        "output_finite": True,
        "backends": {
            name: {key: value for key, value in status.items() if key != "capabilities"}
            for name, status in ck.list_backends().items()
        },
    }
    text = json.dumps(report, indent=2) + "\n"
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()
