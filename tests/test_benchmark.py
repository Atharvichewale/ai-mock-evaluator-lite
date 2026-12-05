"""Benchmark: metrics vs the teacher CSV, optional CER labels, outputs (MOCK mode, the two sample sheets)."""

from __future__ import annotations

import json
import sys

import pytest

from src.config import ROOT_DIR

sys.path.insert(0, str(ROOT_DIR / "scripts"))
import benchmark  # noqa: E402


def test_edit_distance_and_teacher_values():
    assert benchmark.edit_distance("kitten", "sitting") == 3 and benchmark.edit_distance("", "ab") == 2
    assert benchmark.teacher_value("", 2) == (0.0, "")
    assert benchmark.teacher_value("1.5", 2) == (1.5, "")
    assert benchmark.teacher_value("NC", 2)[0] is None and benchmark.teacher_value("3", 2)[0] is None


def test_labels_are_optional(tmp_path):
    (tmp_path / "template.json").write_text(json.dumps({"answers": {"21": "x"}}), encoding="utf-8")
    (tmp_path / "Student_1.json").write_text(json.dumps({"sheet": "Student_1", "answers": {"21": "abc", "22": ""}}),
                                             encoding="utf-8")
    (tmp_path / "Student_2.json").write_text(json.dumps({"sheet": "Student_2", "answers": {"21": " "}}),
                                             encoding="utf-8")
    labels = benchmark.load_labels(tmp_path)
    assert labels == {"Student_1": {21: "abc"}}  # template and empty sheets ignored

    from src.schemas import SheetTranscription, StudentAnswer
    tx = SheetTranscription(sheet_name="Student_1", answers={21: StudentAnswer(question_no=21, text="ABd")})
    m = benchmark.cer_metrics(labels, {"Student_1": tx})
    assert m["cer"] == pytest.approx(33.3) and m["labelled_sheets"] == 1 and "indicative" in m["note"]
    assert benchmark.cer_metrics({}, {})["cer"] is None


def test_benchmark_end_to_end_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    rc = benchmark.main(["--sheet-dir", str(ROOT_DIR / "data" / "samples"), "--sheets", "Student_1,Student_2",
                         "--profiles", "qwen3-1.7b", "qwen3-4b-instruct", "--out", str(tmp_path)])
    assert rc == 0
    res = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert res["mock"] and res["n_sheets"] == 2 and set(res["profiles"]) == {"qwen3-1.7b", "qwen3-4b-instruct"}
    st = res["stage1"]
    assert st["mcq_labelled"] == 40 and st["integrity_fpr"] is not None and st["peak_ram_gb"] > 0
    m = res["profiles"]["qwen3-1.7b"]
    assert m["short_compared"] > 0 and m["short_mae"] is not None and m["total_mae"] is not None
    assert m["seconds_per_sheet"] >= m["grade_seconds_per_sheet"]
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "MOCK" in md and "Old version (GPU, Kaggle T4)" in md and "0.53" in md and "not measured" in md
    assert (tmp_path / "benchmark_questions.csv").exists() and (tmp_path / "benchmark_sheets.csv").exists()
