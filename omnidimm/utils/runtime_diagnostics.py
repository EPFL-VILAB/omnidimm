# Copyright 2026 EPFL VILAB
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Per-rank runtime diagnostics — faulthandler, heartbeat thread, NCCL trace."""

from __future__ import annotations

import datetime as _dt
import faulthandler
import os
import socket
import threading
import time as _time
from pathlib import Path
from typing import Any

_state_lock = threading.Lock()
_state: dict[str, Any] = {
    "iter": -1,
    "last_keys": (),
    "last_update_ts": 0.0,
    "started_at": 0.0,
}
_setup_done = False
_rank = -1
_diag_dir: Path | None = None
_iter_log_file = None  # set in setup_runtime_diagnostics; appended to per step


def _utcnow_str() -> str:
    return _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _is_disabled(*names: str) -> bool:
    """True if OMNIDIMM_DIAG_DISABLE or any of `names` is set to a truthy value."""
    truthy = {"1", "true", "yes", "on"}
    if os.environ.get("OMNIDIMM_DIAG_DISABLE", "").strip().lower() in truthy:
        return True
    for n in names:
        if os.environ.get(n, "").strip().lower() in truthy:
            return True
    return False


def _set_nccl_env_defaults() -> None:
    if _is_disabled("OMNIDIMM_DIAG_DISABLE_NCCL_DEFAULTS"):
        return
    defaults = {
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        # PyTorch's ProcessGroupNCCL heartbeat default is 600s; 600s also covers
        # the slow-init phase on large clusters where one node lags during
        # predownload + checkpoint load. Don't go shorter unless you've
        # confirmed init reliably completes faster on your cluster.
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "600",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        # NCCL socket-level timeout for any single bootstrap/control op.
        "NCCL_SOCKET_TIMEOUT_MS": "600000",
    }
    # NCCL ring-buffer of recent collectives — dumped on watchdog timeout so we
    # can see exactly which collective each rank was stuck on. Has been
    # implicated in mid-training hangs in some torch versions; gated separately.
    if not _is_disabled("OMNIDIMM_DIAG_DISABLE_FLIGHT_RECORDER"):
        defaults["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "20000"
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


def _set_per_rank_cache_dirs() -> None:
    """Give each rank its own torchinductor + Triton cache."""
    if _is_disabled("OMNIDIMM_DIAG_DISABLE_CACHE_DIRS"):
        return
    local_rank = os.environ.get("LOCAL_RANK", "0")
    rank = os.environ.get("RANK", "0")
    # Use both LOCAL_RANK and RANK in the path so multi-node runs also separate.
    suffix = f"local{local_rank}_rank{rank}"
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_cache_{suffix}"
    )
    os.environ.setdefault(
        "TRITON_CACHE_DIR", f"/tmp/triton_cache_{suffix}"
    )


def setup_runtime_diagnostics(
    log_dir: str | os.PathLike[str] | None = None,
    heartbeat_interval_sec: float = 30.0,
    stack_dump_interval_sec: int = 60,
) -> None:
    """Idempotent. Call once per process, as early as possible."""
    global _setup_done, _rank, _diag_dir, _iter_log_file
    if _setup_done:
        return
    _setup_done = True

    master_disabled = _is_disabled()  # OMNIDIMM_DIAG_DISABLE only

    _set_nccl_env_defaults()
    _set_per_rank_cache_dirs()

    _rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    host = socket.gethostname()

    resolved = (
        log_dir
        or os.environ.get("OMNIDIMM_DIAG_DIR")
        or (
            os.path.join(os.environ["BOLT_ARTIFACT_DIR_PARENT"], "slmm_diag")
            if os.environ.get("BOLT_ARTIFACT_DIR_PARENT")
            else None
        )
        or "/tmp/slmm_diag"
    )
    _diag_dir = Path(resolved)
    _diag_dir.mkdir(parents=True, exist_ok=True)

    fault_path = _diag_dir / f"fault_rank{_rank:04d}_{host}.log"
    fault_file = open(fault_path, "a", buffering=1)
    fault_file.write(
        f"=== {_utcnow_str()} rank={_rank} local_rank={local_rank} "
        f"world={world_size} host={host} pid={os.getpid()} START ===\n"
    )
    # Crash-dump is the cheapest, least invasive piece — leave it on even with
    # master kill switch so SIGSEGV still produces a Python + native stack.
    faulthandler.enable(file=fault_file, all_threads=True)

    if master_disabled:
        fault_file.write(
            f"=== {_utcnow_str()} OMNIDIMM_DIAG_DISABLE=1 — periodic dump, "
            f"heartbeat, and per-iter log are OFF ===\n"
        )
        print(
            f"[slmm-diag] rank={_rank} pid={os.getpid()} host={host} "
            f"DISABLED via OMNIDIMM_DIAG_DISABLE — only crash-dump faulthandler is on. "
            f"fault_log={fault_path}",
            flush=True,
        )
        return

    if not _is_disabled("OMNIDIMM_DIAG_DISABLE_PERIODIC_DUMP"):
        faulthandler.dump_traceback_later(
            timeout=stack_dump_interval_sec, repeat=True, file=fault_file, exit=False
        )
    try:
        import signal as _signal

        faulthandler.register(
            _signal.SIGUSR1, file=fault_file, all_threads=True, chain=True
        )
    except Exception:
        pass

    hb_file = None
    hb_path = None
    if not _is_disabled("OMNIDIMM_DIAG_DISABLE_HEARTBEAT"):
        hb_path = _diag_dir / f"heartbeat_rank{_rank:04d}_{host}.log"
        hb_file = open(hb_path, "a", buffering=1)
        _state["started_at"] = _time.time()
        _state["last_update_ts"] = _state["started_at"]

    # Per-iter log: one line per training step, line-buffered so the very last
    # line written is always preserved even on hard SIGSEGV. Use this to find
    # exactly which step + sample keys the rank was on when it died.
    iter_path = None
    if not _is_disabled("OMNIDIMM_DIAG_DISABLE_ITER_LOG"):
        iter_path = _diag_dir / f"iter_rank{_rank:04d}_{host}.log"
        _iter_log_file = open(iter_path, "a", buffering=1)
        _iter_log_file.write(
            f"=== {_utcnow_str()} rank={_rank} pid={os.getpid()} START ===\n"
        )

    if hb_file is not None:
        def _heartbeat_loop() -> None:
            while True:
                try:
                    with _state_lock:
                        snap = dict(_state)
                    now = _time.time()
                    hb_file.write(
                        f"{_utcnow_str()} rank={_rank} local_rank={local_rank} "
                        f"host={host} iter={snap['iter']} "
                        f"since_update_sec={now - snap['last_update_ts']:.1f} "
                        f"uptime_sec={now - snap['started_at']:.1f} "
                        f"keys={list(snap['last_keys'])}\n"
                    )
                except Exception as exc:
                    try:
                        hb_file.write(f"{_utcnow_str()} heartbeat_err={exc!r}\n")
                    except Exception:
                        pass
                _time.sleep(heartbeat_interval_sec)

        threading.Thread(
            target=_heartbeat_loop, name="slmm-heartbeat", daemon=True
        ).start()

    print(
        f"[slmm-diag] rank={_rank} pid={os.getpid()} host={host} "
        f"fault_log={fault_path} heartbeat_log={hb_path} iter_log={iter_path}",
        flush=True,
    )


def record_iter(it: int, sample: Any = None) -> None:
    """Mark progress for the heartbeat thread + write a per-iter log line."""
    if not _setup_done:
        return
    keys: tuple[str, ...] = ()
    try:
        if isinstance(sample, dict):
            k = sample.get("__key__")
            if hasattr(k, "tolist"):
                k = k.tolist()
            if isinstance(k, (list, tuple)):
                keys = tuple(str(x) for x in list(k))
            elif k is not None:
                keys = (str(k),)
    except Exception:
        keys = ()
    now = _time.time()
    with _state_lock:
        _state["iter"] = it
        # heartbeat snapshot keeps only first 4 to keep the line short
        _state["last_keys"] = keys[:4]
        _state["last_update_ts"] = now
    if _iter_log_file is not None:
        try:
            _iter_log_file.write(
                f"{_utcnow_str()} rank={_rank} iter={it} keys={list(keys)}\n"
            )
        except Exception:
            pass
