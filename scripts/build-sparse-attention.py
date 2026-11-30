#!/usr/bin/env python3
"""Rebuild the isolated experimental QSA shader (glslang 15.2 reference build).

Compiler versions may produce different valid SPIR-V. This local reproduction
gate pins the reviewed bytes; CI independently compiles and validates both source
and the shipped module without comparing bytes across compiler versions.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "cd83295b14a732640a3e4d0da1bd2d5252443a6c8958bf32074aa2499bb250a9"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the shipped binary")
    parser.add_argument("--tool-dir", type=Path, help="directory containing glslangValidator and spirv-val")
    args = parser.parse_args()

    def tool(name: str) -> str:
        candidate = str(args.tool_dir / name) if args.tool_dir else shutil.which(name)
        if not candidate or not Path(candidate).is_file():
            parser.error(f"{name} is required; install glslang-tools and spirv-tools")
        return candidate

    source = ROOT / "crates/nextora-engine/shaders/sparse_attention.comp"
    destination = ROOT / "crates/nextora-engine/src/vulkan/sparse_attention.spv"
    with tempfile.TemporaryDirectory(prefix="nextora-sparse-attention-") as temporary:
        generated = Path(temporary) / "sparse_attention.spv"
        subprocess.run(
            [tool("glslangValidator"), "-V", "--target-env", "vulkan1.1", str(source), "-o", str(generated)],
            check=True,
        )
        subprocess.run([tool("spirv-val"), "--target-env", "vulkan1.1", str(generated)], check=True)
        data = generated.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != EXPECTED_SHA256:
            parser.error(
                f"unexpected shader SHA-256 {digest}; review and validate the new source/compiler "
                "before updating EXPECTED_SHA256 (reference compiler: glslang 15.2)"
            )
        if args.check:
            if not destination.is_file() or destination.read_bytes() != data:
                parser.error("shipped sparse_attention.spv differs from the validated reproduction")
        else:
            shutil.copyfile(generated, destination)
        print(f"sparse_attention.spv: {digest}; SPIR-V validation and reproduction passed")


if __name__ == "__main__":
    main()
