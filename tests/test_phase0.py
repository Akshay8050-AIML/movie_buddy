"""Phase 0 verification tests: workspace layout, .gitignore, dependencies, and /health."""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app

ROOT = Path(__file__).resolve().parent.parent


def _get_rss_mb() -> float:
    """Measure current process Resident Set Size in MB without third-party packages."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        fn = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_uint32]
        fn.restype = ctypes.c_int
        ok = fn(handle, ctypes.byref(counters), counters.cb)
        assert ok, "K32GetProcessMemoryInfo failed"
        return counters.WorkingSetSize / (1024 * 1024)

    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return kb / 1024.0
    return 0.0


def test_required_directories_and_files_exist() -> None:
    expected = [
        "src/ingest",
        "src/retrieval",
        "src/guardrails",
        "src/api",
        "static",
        "tests",
        "data",
        "chroma_db",
        "requirements.txt",
        ".gitignore",
        ".env.example",
        "runtime.txt",
    ]
    for rel in expected:
        assert (ROOT / rel).exists(), f"Missing expected path: {rel}"


def test_gitignore_hides_env_and_venv() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = [line.strip() for line in gitignore.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert ".env" in lines
    assert ".venv/" in lines
    assert "__pycache__/" in lines


def test_env_example_documents_required_vars() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=" in env_example
    assert "BAAI/bge-small-en-v1.5" in env_example


def test_no_pytorch_or_sentence_transformers() -> None:
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in reqs
    assert "sentence-transformers" not in reqs
    assert "torch" not in sys.modules
    assert "sentence_transformers" not in sys.modules


def test_phase0_dependencies_importable() -> None:
    for pkg in ("fastapi", "uvicorn", "openpyxl", "fastembed", "chromadb", "groq", "dotenv", "httpx"):
        importlib.import_module(pkg)


def test_health_endpoint_ok_and_low_memory() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "movie-buddy"
    rss_mb = _get_rss_mb()
    assert 0.0 < rss_mb < 150.0, f"Unexpected baseline RSS: {rss_mb:.1f} MB"
