"""Cost estimate: always-on vs batch vs spot, monthly caps, INR, measured-time input."""

from __future__ import annotations

import json
import sys

import pytest

from src.config import ROOT_DIR

sys.path.insert(0, str(ROOT_DIR / "scripts"))
import estimate_cost  # noqa: E402


def test_batch_hours_and_prices():
    e = estimate_cost.estimate(180, 5000, 30, 10, 85)
    assert e["work_hours"] == 250 and e["batch_hours"] == 255 and e["fits"]
    hetzner = e["rows"][0]
    assert hetzner["always_on"] == 163 and hetzner["batch"] == pytest.approx(255 * 0.2233, abs=0.01)
    assert e["spot"] == (pytest.approx(255 * 0.14, abs=0.01), pytest.approx(255 * 0.17, abs=0.01))


def test_batch_is_capped_at_the_monthly_price_and_capacity_warns():
    e = estimate_cost.estimate(900, 5000, 30, 10, 85)  # 1250 h of work > 730 h in a month
    assert not e["fits"] and all(r["batch"] <= r["always_on"] for r in e["rows"])
    assert "not enough" in estimate_cost.to_markdown(e, "test")


def test_reads_measured_time_and_refuses_mock(tmp_path, capsys):
    bench = {"mock": False, "n_sheets": 4, "machine_short": "CPU, 8 vCPU", "date": "2026-12-05 10:00",
             "profiles": {"qwen3-1.7b": {"seconds_per_sheet": 150.0}}}
    p = tmp_path / "benchmark.json"
    p.write_text(json.dumps(bench), encoding="utf-8")
    assert estimate_cost.main(["--benchmark", str(p), "--inr", "85"]) == 0
    out = capsys.readouterr().out
    assert "150 s per sheet" in out and "measured" in out and "₹" in out and "July 2026" in out
    p.write_text(json.dumps({**bench, "mock": True}), encoding="utf-8")
    with pytest.raises(SystemExit):
        estimate_cost.main(["--benchmark", str(p)])


def test_batch_queue_is_resumable(tmp_path, monkeypatch):
    """A second run skips sheets that already have a report (spot interruption / reboot)."""
    import shutil

    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    import run_batch

    exam = tmp_path / "queue" / "demo"
    (exam / "sheets").mkdir(parents=True)
    shutil.copy(ROOT_DIR / "data" / "samples" / "demo_answer_key.json", exam / "key.json")
    shutil.copy(ROOT_DIR / "data" / "samples" / "Student_answer.pdf", exam / "sheets" / "Student_answer.pdf")
    (exam / "sheets" / "broken.pdf").write_bytes(b"not a pdf")
    assert run_batch.run(tmp_path / "queue") == {"graded": 1, "skipped": 0, "failed": 1}
    assert (exam / "results" / "Student_answer" / "Student_answer_report.json").exists()
    assert (exam / "results" / "broken" / "error.json").exists()
    assert run_batch.run(tmp_path / "queue")["skipped"] == 1
