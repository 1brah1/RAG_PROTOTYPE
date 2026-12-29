import json
from pathlib import Path

import pytest

from edge_rag import rag as rag_module
from edge_rag import telemetry
from edge_rag.benchmark import run_benchmark
from edge_rag.config import Settings
from edge_rag.evaluate import evaluate_faithfulness
from edge_rag.inference.base import InferenceClient
from edge_rag.rag import RAGOrchestrator
from edge_rag.types import GenerationResult, GPUSnapshot, RetrievedChunk

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
CHUNK = RetrievedChunk(chunk_id="c1", text="Peak memory bandwidth 102 GB/s", filename="a.pdf", page=8)


class FakeClient(InferenceClient):
    provider_name = "fake"
    model_name = "fake-model"

    def __init__(self, local=True, judge='{"total_claims": 2, "supported_claims": 1}'):
        self.local = local
        self.judge = judge

    @property
    def uses_local_gpu(self):
        return self.local

    def generate(self, prompt, system_prompt, max_tokens, temperature):
        text = "102 GB/s" if system_prompt == rag_module.SYSTEM_PROMPT else self.judge
        return GenerationResult(text=text, ttft_seconds=0.5, generation_seconds=2.0, output_tokens=10)


class FakeIndexer:
    def __init__(self, chunks):
        self.chunks = chunks

    def similarity_search(self, query, top_k):
        return self.chunks[:top_k]


def make_rag(client, chunks=(CHUNK,)):
    return RAGOrchestrator(Settings(), FakeIndexer(list(chunks)), client)


@pytest.fixture
def gpu_readings(monkeypatch):
    """Feed nvidia-smi memory readings in order; returns the ones not consumed yet."""
    readings = []

    def snapshot():
        return GPUSnapshot("2026-01-01T00:00:00Z", readings.pop(0), 0.0, True)

    monkeypatch.setattr(telemetry, "read_nvidia_smi_snapshot", snapshot)
    return readings


def test_answer_has_sources_speed_and_faithfulness(gpu_readings):
    gpu_readings += [100.0, 200.0]
    result = make_rag(FakeClient()).ask("bandwidth?")
    assert result.answer == "102 GB/s\n\nSources:\n- filename=a.pdf, page=8, chunk_id=c1"
    assert result.tokens_per_second == 5.0
    assert result.faithfulness_score == 0.5


def test_no_retrieved_chunks_means_i_do_not_know():
    result = make_rag(FakeClient(), chunks=()).ask("anything")
    assert result.answer.startswith("I do not know.")
    assert result.sources == []


def test_remote_provider_reports_no_vram(gpu_readings):
    gpu_readings += [7315.0, 7315.0]
    report = run_benchmark(make_rag(FakeClient(local=False)), ["q"], runs_per_query=1)
    vram = report["queries"]["q"]["summary"]["peak_vram_mb"]
    assert vram["max"] is None
    assert vram["variability"] == "not applicable (remote inference)"
    assert gpu_readings == [7315.0, 7315.0]  # nvidia-smi was never asked


def test_model_left_over_from_last_run_does_not_count(gpu_readings, tmp_path):
    gpu_readings += [7315.0, 5305.0, 5305.0, 5305.0]
    output = tmp_path / "out" / "report.json"
    report = run_benchmark(make_rag(FakeClient()), ["q"], runs_per_query=2, output_path=str(output))
    assert report["queries"]["q"]["summary"]["peak_vram_mb"]["max"] == 5305.0
    assert json.loads(output.read_text(encoding="utf-8")) == report


def test_judge_failure_goes_to_stderr_not_stdout(capsys):
    assert evaluate_faithfulness(FakeClient(judge="not json"), "q", "a", "ctx") == (0.0, 0, 0)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Failed to evaluate faithfulness" in captured.err


def test_judge_score_never_exceeds_one():
    client = FakeClient(judge='Sure: {"total_claims": 2, "supported_claims": 5}')
    assert evaluate_faithfulness(client, "q", "a", "ctx") == (1.0, 2, 2)


@pytest.mark.parametrize("name", ["local_q4", "local_q8", "nim"])
def test_published_summary_matches_raw_runs(name):
    summary = json.loads((BENCHMARKS / "benchmark_summary_jetson_multi.json").read_text("utf-8"))[name]
    report = json.loads((BENCHMARKS / f"benchmark_report_{name}_jetson_multi.json").read_text("utf-8"))
    for row in summary["queries"]:
        runs = report["queries"][row["query"]]["runs"]
        assert len(runs) == 10
        assert row["ttft_mean"] == pytest.approx(sum(r["ttft_seconds"] for r in runs) / 10)
        assert row["tps_mean"] == pytest.approx(sum(r["tokens_per_second"] for r in runs) / 10)
        measured = max(r["telemetry_post"]["memory_used_mb"] for r in runs)
        assert row["peak_vram_max"] == (None if name == "nim" else measured)
