from __future__ import annotations

import json
import os
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        torch.backends.cudnn.benchmark = not deterministic
    except ImportError:
        pass


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def exclusive_lock(path: Path):
    """Nonblocking OS lock, automatically released if the process exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process is using this run/results file: {path}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def capture_rng(loader) -> dict:
    """Capture epoch-boundary random state, including the sampler generator."""
    import numpy as np
    import torch
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": loader.generator.get_state() if loader.generator is not None else None,
    }


def restore_rng(state: dict, loader) -> None:
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    if state["loader"] is not None and loader.generator is not None:
        loader.generator.set_state(state["loader"].cpu())


def _least_busy_cuda_index(device_count: int, device_uuids: tuple[str, ...] = ()) -> int:
    """Choose the lowest-utilization visible GPU using nvidia-smi when possible."""
    if device_count < 2:
        return 0
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        physical = []
        for line in completed.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 5:
                continue
            index, uuid, pci, utilization, free_memory = fields
            physical.append((index, uuid, pci, int(utilization), int(free_memory)))
        if device_uuids:
            gpu_load = {row[1].removeprefix("GPU-").lower(): row[3:] for row in physical}
            candidates = []
            for index, uuid in enumerate(device_uuids):
                if uuid in gpu_load:
                    utilization, free = gpu_load[uuid]
                    candidates.append((utilization, -free, index))
            return min(candidates)[2] if candidates else 0
        # Fallback for builds without GPU UUIDs. The launcher uses PCI_BUS_ID.
        physical.sort(key=lambda row: row[2])
        if visibility:
            entries = [entry.strip() for entry in visibility.split(",")[:device_count]]
            visible = []
            for entry in entries:
                matches = [
                    row for i, row in enumerate(physical)
                    if str(i) == entry or row[1].startswith(entry)
                ]
                if len(matches) != 1:
                    return 0
                visible.append(matches[0])
        else:
            visible = physical
        candidates = [(util, -free, i) for i, (_, _, _, util, free) in enumerate(visible[:device_count])]
        if candidates:
            return min(candidates)[2]
    except (FileNotFoundError, OSError, subprocess.SubprocessError, ValueError):
        pass
    return 0


def choose_device(requested: str) -> str:
    import torch

    requested = requested.strip().lower()
    if requested == "auto":
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            uuids = ()
            if count > 1:
                try:
                    uuids = tuple(
                        str(torch.cuda.get_device_properties(i).uuid).lower().removeprefix("gpu-")
                        for i in range(count)
                    )
                except (AttributeError, AssertionError, RuntimeError):
                    pass
            requested = f"cuda:{_least_busy_cuda_index(count, uuids)}"
        elif (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            requested = "mps"
        else:
            requested = "cpu"

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA device {requested!r} was requested, but CUDA is unavailable."
            )
        try:
            parsed = torch.device(requested)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"Invalid CUDA device: {requested!r}") from error
        index = 0 if parsed.index is None else parsed.index
        count = torch.cuda.device_count()
        if index < 0 or index >= count:
            raise ValueError(
                f"CUDA device cuda:{index} does not exist; found {count} CUDA device(s)."
            )
        torch.cuda.set_device(index)
        return f"cuda:{index}"

    if requested == "mps":
        if not (
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested, but it is unavailable.")
        return requested
    if requested == "cpu":
        return requested
    raise ValueError(f"Unsupported device: {requested!r}")
