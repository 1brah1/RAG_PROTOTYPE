import pytest

from edge_rag.config import Settings
from edge_rag.inference.cloud_provider import CloudProvider
from edge_rag.inference.factory import create_inference_client
from edge_rag.inference.local_provider import LocalProvider
from edge_rag.ingestion import split_text
from edge_rag.security import scan_for_nvapi_tokens


def test_split_text_overlaps_and_covers_everything():
    text = "".join(chr(ord("a") + i % 26) for i in range(50))
    chunks = split_text(text, chunk_size=20, chunk_overlap=5)
    assert chunks[0] == text[:20]
    assert chunks[1][:5] == chunks[0][-5:]
    assert chunks[0] + "".join(chunk[5:] for chunk in chunks[1:]) == text


def test_split_text_handles_blank_input_and_bad_overlap():
    assert split_text("   ", 10, 2) == []
    with pytest.raises(ValueError):
        split_text("abc", 10, 10)


def test_settings_come_from_env(monkeypatch):
    monkeypatch.setenv("INFERENCE_PROVIDER", " NIM ")
    monkeypatch.setenv("TELEMETRY_ENABLED", "false")
    settings = Settings.from_env()
    settings.validate()
    assert settings.inference_provider == "nim"
    assert settings.telemetry_enabled is False


@pytest.mark.parametrize(
    "overrides",
    [{"inference_provider": "other"}, {"chunk_overlap": 1000}, {"top_k": 0}, {"benchmark_runs": 0}],
)
def test_invalid_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        Settings(**overrides).validate()


def test_factory_picks_provider_and_marks_who_uses_the_gpu():
    local = create_inference_client(Settings(), model_override="some-model")
    nim = create_inference_client(Settings(inference_provider="nim", nvidia_api_key="placeholder"))
    assert isinstance(local, LocalProvider)
    assert local.model_name == "some-model"
    assert local.uses_local_gpu is True
    assert isinstance(nim, CloudProvider)
    assert nim.uses_local_gpu is False


def test_nim_needs_an_api_key():
    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        create_inference_client(Settings(inference_provider="nim"))


def test_secret_scan_finds_keys_but_skips_placeholders(tmp_path):
    (tmp_path / "ok.md").write_text("nvapi-REPLACE_ME_WITH_YOUR_OWN_KEY", encoding="utf-8")
    assert scan_for_nvapi_tokens(str(tmp_path)) == []
    leaked = tmp_path / "leaked.txt"
    leaked.write_text("nvapi-" + "a" * 40, encoding="utf-8")
    assert scan_for_nvapi_tokens(str(tmp_path)) == [str(leaked)]
