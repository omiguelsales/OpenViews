"""Benchmark de tempo e memória para o OpenViews (100k, 1M e 5M de linhas)."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc
import zipfile

try:
    import resource
except ImportError:
    resource = None

try:
    import psutil
except ImportError:
    psutil = None

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from openviews import engine as ov_engine
    from openviews import project as ov_project

    HAS_OPENVIEWS = True
except ImportError:
    ov_engine = None
    ov_project = None
    HAS_OPENVIEWS = False


def _peak_rss_mb() -> float:
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # No macOS ru_maxrss vem em bytes; no Linux, em KiB.
        if sys.platform == "darwin":
            return rss / (1024 * 1024)
        return rss / 1024

    if psutil is not None:
        mem = psutil.Process().memory_info()
        # No Windows, peak_wset registra o pico de memória física do processo.
        rss = getattr(mem, "peak_wset", None) or mem.rss
        return rss / (1024 * 1024)

    return 0.0


def generate_csv(path: Path, n_rows: int, seed: int = 42) -> float:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    chunk_size = min(n_rows, 250_000)
    first = True

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    remaining = n_rows
    while remaining > 0:
        cur = min(chunk_size, remaining)
        x1 = rng.normal(10.0, 2.0, cur)
        x2 = rng.normal(5.0, 1.0, cur)
        eps = rng.normal(0.0, 1.0, cur)
        y = 2.0 + 0.5 * x1 - 1.2 * x2 + eps
        chunk = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        chunk.to_csv(path, mode="w" if first else "a", header=first, index=False)
        first = False
        remaining -= cur

    return time.perf_counter() - t0


def _atomic_write_ov_fallback(
    target: Path,
    df: pd.DataFrame,
    history: list[str],
) -> None:
    """Fallback apenas quando o pacote openviews não está importável."""
    meta = {
        "format": "openviews-project",
        "format_version": 1,
        "index_type": "range",
        "columns": list(df.columns),
        "history": history,
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")

    fd, tmp_name = tempfile.mkstemp(
        prefix=".bench_ov_", suffix=".tmp", dir=str(target.parent)
    )
    try:
        os.close(fd)
        with zipfile.ZipFile(tmp_name, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("meta.json", meta_bytes)
            with zf.open("data.csv", mode="w", force_zip64=True) as stream:
                df.to_csv(stream, index=False, na_rep="", encoding="utf-8")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def try_run_openviews_engine(
    df: pd.DataFrame,
    ov_path: Path,
    command: str = "ls y c x1 x2",
    compression: str = "STORED",
) -> dict[str, float | int | str]:
    if not HAS_OPENVIEWS:
        t_w0 = time.perf_counter()
        _atomic_write_ov_fallback(ov_path, df, [command])
        ov_write_seconds = time.perf_counter() - t_w0

        gc.collect()
        t_r0 = time.perf_counter()
        with zipfile.ZipFile(ov_path, "r") as zf:
            _ = json.loads(zf.read("meta.json").decode("utf-8"))
            _ = pd.read_csv(zf.open("data.csv"))
        ov_read_seconds = time.perf_counter() - t_r0

        return {
            "mode": "fallback",
            "engine_run_seconds": 0.0,
            "ov_write_seconds": ov_write_seconds,
            "ov_read_seconds": ov_read_seconds,
            "nobs": 0,
        }

    gc.collect()
    t_e0 = time.perf_counter()
    kind, _title, payload = ov_engine.run(df, command)
    engine_run_seconds = time.perf_counter() - t_e0

    equations = [payload] if kind == "equation" else []

    gc.collect()
    t_w0 = time.perf_counter()
    ov_project.save_project(
        ov_path,
        df,
        results=[],
        history=[command],
        equations=equations,
        compression=compression,
    )
    ov_write_seconds = time.perf_counter() - t_w0

    gc.collect()
    t_r0 = time.perf_counter()
    _df_loaded, _results, _history, _meta = ov_project.load_project(ov_path)
    ov_read_seconds = time.perf_counter() - t_r0

    nobs = int(getattr(payload, "nobs", len(df)))
    return {
        "mode": "openviews",
        "engine_run_seconds": engine_run_seconds,
        "ov_write_seconds": ov_write_seconds,
        "ov_read_seconds": ov_read_seconds,
        "nobs": nobs,
    }


def run_benchmark(
    sizes: list[int],
    work_dir: Path,
    max_ov_rows: int,
    keep_files: bool = False,
    compression: str = "STORED",
) -> list[dict]:
    records: list[dict] = []
    work_dir.mkdir(parents=True, exist_ok=True)

    for rows in sizes:
        csv_path = work_dir / f"bench_{rows}.csv"
        ov_path = work_dir / f"bench_{rows}.ov"

        # Gera o CSV sintético fora da janela do tracemalloc.
        gen_seconds = generate_csv(csv_path, rows)
        gc.collect()

        tracemalloc.start()
        tracemalloc.reset_peak()

        t_c0 = time.perf_counter()
        df = pd.read_csv(csv_path)
        csv_read_seconds = time.perf_counter() - t_c0

        if rows <= max_ov_rows:
            metrics = try_run_openviews_engine(
                df,
                ov_path,
                "ls y c x1 x2",
                compression=compression,
            )
            ov_size_mb = ov_path.stat().st_size / (1024 * 1024) if ov_path.exists() else 0.0
            status = "ok"
        else:
            gc.collect()
            t_e0 = time.perf_counter()
            if not HAS_OPENVIEWS:
                raise RuntimeError("Pacote openviews indisponível no benchmark.")
            _kind, _title, payload = ov_engine.run(df, "ls y c x1 x2")
            metrics = {
                "mode": "openviews_no_ov",
                "engine_run_seconds": time.perf_counter() - t_e0,
                "ov_write_seconds": None,
                "ov_read_seconds": None,
                "nobs": int(getattr(payload, "nobs", len(df))),
            }
            ov_size_mb = None
            status = f"skipped_ov_gt_{max_ov_rows}"

        _current, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rec = {
            "rows": rows,
            "status": status,
            "mode": metrics["mode"],
            "nobs": metrics["nobs"],
            "gen_seconds": round(gen_seconds, 4),
            "csv_read_seconds": round(csv_read_seconds, 4),
            "engine_run_seconds": round(float(metrics["engine_run_seconds"]), 4),
            "ov_write_seconds": (
                round(float(metrics["ov_write_seconds"]), 4)
                if metrics["ov_write_seconds"] is not None
                else None
            ),
            "ov_read_seconds": (
                round(float(metrics["ov_read_seconds"]), 4)
                if metrics["ov_read_seconds"] is not None
                else None
            ),
            "ov_size_mb": round(ov_size_mb, 3) if ov_size_mb is not None else None,
            "peak_rss_mb": round(_peak_rss_mb(), 2),
            "tracemalloc_peak_mb": round(tm_peak / (1024 * 1024), 2),
        }
        records.append(rec)

        del df
        gc.collect()
        if not keep_files:
            for p in (csv_path, ov_path):
                if p.exists():
                    p.unlink()

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark do OpenViews.")
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[100_000, 1_000_000, 5_000_000],
        help="Quantidades de linhas a testar.",
    )
    parser.add_argument(
        "--max-ov-rows",
        type=int,
        default=1_000_000,
        help="Limite de linhas para salvar/ler .ov (padrão: 1_000_000).",
    )
    parser.add_argument(
        "--compression",
        choices=["DEFLATE", "STORED", "AUTO"],
        default="STORED",
        help="Compressão do .ov durante o benchmark.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("bench_artifacts"),
        help="Diretório temporário para CSV/.ov.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_results.json"),
        help="Arquivo JSON de saída.",
    )
    parser.add_argument(
        "--keep-files",
        action="store_true",
        help="Mantém os arquivos CSV e .ov após cada cenário.",
    )
    args = parser.parse_args()

    records = run_benchmark(
        sizes=args.sizes,
        work_dir=args.work_dir,
        max_ov_rows=args.max_ov_rows,
        keep_files=args.keep_files,
        compression=args.compression,
    )
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(records, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
