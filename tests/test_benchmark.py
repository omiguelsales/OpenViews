import json
from pathlib import Path

from openviews.benchmark_openviews import run_benchmark


def test_benchmark_smoke_1000_rows(tmp_path: Path):
    output = tmp_path / "bench.json"
    records = run_benchmark(
        sizes=[1_000],
        work_dir=tmp_path / "work",
        max_ov_rows=10_000,
        keep_files=False,
    )
    output.write_text(json.dumps(records), encoding="utf-8")

    assert len(records) == 1
    rec = records[0]
    assert rec["rows"] == 1_000
    assert rec["status"] == "ok"
    assert rec["mode"] == "openviews"
    assert rec["nobs"] == 1_000
    assert rec["ov_size_mb"] is not None and rec["ov_size_mb"] > 0
    assert rec["peak_rss_mb"] > 0
    assert rec["tracemalloc_peak_mb"] > 0
