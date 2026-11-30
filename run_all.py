"""Run RECAST without installing or modifying any dependencies."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"


def raise_file_descriptor_limit() -> None:
    """Best-effort Linux guard against DataLoader pipe exhaustion."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 4096), hard), hard))
    except (ImportError, OSError, ValueError):
        pass


if __name__ == "__main__":
    # Must be set before PyTorch initializes CUDA to make deterministic CuBLAS
    # operations honor the reproducibility setting.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Expandable CUDA segments reduce allocator fragmentation when a shared GPU
    # has changing memory pressure from other users.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    raise_file_descriptor_limit()
    sys.path.insert(0, str(SOURCE_ROOT))
    from recast.cli import main

    arguments = sys.argv[1:]
    command = (
        arguments.pop(0)
        if arguments and arguments[0] in {"run", "aggregate"}
        else "run"
    )
    if not any(arg == "--config" or arg.startswith("--config=") for arg in arguments):
        arguments = [
            "--config",
            str(PROJECT_ROOT / "configs" / "full.toml"),
            *arguments,
        ]
    if not any(
        argument == "--workers" or argument.startswith("--workers=")
        for argument in arguments
    ):
        arguments = ["--workers", "0", *arguments]
    main([command, *arguments])
