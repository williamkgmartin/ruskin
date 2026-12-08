"""Offline/mocked tests for Hugging Face Hub model resolution, adapter publishing, and dataset loading."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ruskin.data import load_hf_dataset
from ruskin.hf_hub import _is_hf_model_spec, push_adapter, resolve_model_path


def test_is_hf_model_spec(tmp_path):
    local_file = tmp_path / "model.gguf"
    local_file.write_bytes(b"GGUF")
    assert not _is_hf_model_spec("")
    assert not _is_hf_model_spec(str(local_file))
    assert not _is_hf_model_spec("/abs/path/model.gguf")
    assert not _is_hf_model_spec("./rel/model.gguf")
    assert not _is_hf_model_spec("~/models/model.gguf")
    assert _is_hf_model_spec("hf:unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS")
    assert _is_hf_model_spec("hf://unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS")
    assert _is_hf_model_spec("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS")


def _install_fake_hf_hub(monkeypatch, repo_files: list[str]):
    downloaded: list[tuple[str, str]] = []
    listed_repos: list[str] = []

    class FakeHfApi:
        def list_repo_files(self, repo_id: str) -> list[str]:
            listed_repos.append(repo_id)
            return list(repo_files)

    def fake_download(repo_id: str, filename: str) -> str:
        downloaded.append((repo_id, filename))
        return f"/cache/{repo_id}/{filename}"

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = FakeHfApi
    fake_mod.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    return listed_repos, downloaded


@pytest.mark.parametrize(
    "spec",
    [
        "hf:unsloth/Qwen3.5-35B-A3B-GGUF:UD-IQ4_XS",
        "hf://unsloth/Qwen3.5-35B-A3B-GGUF:UD-IQ4_XS",
        "unsloth/Qwen3.5-35B-A3B-GGUF:UD-IQ4_XS",
    ],
)
def test_resolve_model_path_prefixes_and_single_file(monkeypatch, spec):
    files = [
        "README.md",
        "Qwen3.5-35B-A3B-UD-IQ4_XS.gguf",
        "Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf",
    ]
    listed, downloaded = _install_fake_hf_hub(monkeypatch, files)
    out = resolve_model_path(spec)
    assert listed == ["unsloth/Qwen3.5-35B-A3B-GGUF"]
    assert downloaded == [("unsloth/Qwen3.5-35B-A3B-GGUF", "Qwen3.5-35B-A3B-UD-IQ4_XS.gguf")]
    assert out == "/cache/unsloth/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf"


def test_resolve_model_path_multishard_folder_returns_shard_1(monkeypatch):
    files = [
        "UD-IQ3_S/Model-UD-IQ3_S-00003-of-00003.gguf",
        "UD-IQ3_S/Model-UD-IQ3_S-00001-of-00003.gguf",
        "UD-IQ3_S/Model-UD-IQ3_S-00002-of-00003.gguf",
        "UD-Q4_K_XL/Model-UD-Q4_K_XL-00001-of-00002.gguf",
    ]
    _, downloaded = _install_fake_hf_hub(monkeypatch, files)
    out = resolve_model_path("hf:org/Model-GGUF:UD-IQ3_S")
    assert [f for _, f in downloaded] == [
        "UD-IQ3_S/Model-UD-IQ3_S-00001-of-00003.gguf",
        "UD-IQ3_S/Model-UD-IQ3_S-00002-of-00003.gguf",
        "UD-IQ3_S/Model-UD-IQ3_S-00003-of-00003.gguf",
    ]
    assert out.endswith("00001-of-00003.gguf")


def test_resolve_model_path_errors(monkeypatch):
    _install_fake_hf_hub(monkeypatch, ["README.md"])
    with pytest.raises(ValueError, match="quant selector"):
        resolve_model_path("hf:org/Model-GGUF")
    with pytest.raises(ValueError, match="Invalid Hugging Face model spec"):
        resolve_model_path("hf:org/Model-GGUF:")
    with pytest.raises(FileNotFoundError, match="No .gguf files found"):
        resolve_model_path("hf:org/Model-GGUF:Q4_K_M")

    _install_fake_hf_hub(monkeypatch, ["Model-Q4_K_M.gguf"])
    with pytest.raises(FileNotFoundError, match="No GGUF matching quant"):
        resolve_model_path("hf:org/Model-GGUF:IQ2_XXS")


def test_resolve_model_path_local_passthrough(tmp_path):
    p = tmp_path / "local.gguf"
    p.write_bytes(b"GGUF")
    assert resolve_model_path(str(p)) == str(p)


@pytest.mark.parametrize("repo_arg", ["alice/my-adapter", "hf:alice/my-adapter", "hf://alice/my-adapter"])
def test_push_adapter_uploads_and_generates_card(monkeypatch, tmp_path, repo_arg):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "adapter.gguf").write_bytes(b"GGUF")
    (run_dir / "adapter.safetensors").write_bytes(b"ST")
    (run_dir / "args.json").write_text(
        json.dumps(
            {
                "resolved_arch": "qwen4exp",
                "model": "hf:unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
                "gpu_name": "RTX 4060",
                "elapsed_str": "2m10s",
                "preset": "fast",
                "rank": 16,
                "alpha": 32.0,
            }
        ),
        encoding="utf-8",
    )

    api_mock = MagicMock()
    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = lambda: api_mock
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    url = push_adapter(run_dir, repo_arg, private=True)
    assert url == "https://huggingface.co/alice/my-adapter"
    api_mock.create_repo.assert_called_once_with(repo_id="alice/my-adapter", exist_ok=True, private=True)

    uploaded = {call.kwargs["path_in_repo"] for call in api_mock.upload_file.call_args_list}
    assert uploaded == {"adapter.gguf", "adapter.safetensors", "args.json", "README.md"}

    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "library_name: ruskin" in readme
    assert "  - qwen4exp" in readme
    assert "# alice/my-adapter" in readme
    assert "RTX 4060" in readme


def test_push_adapter_auto_exports_sparse(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "args.json").write_text(json.dumps({"model": "base.gguf", "alpha": 16.0}), encoding="utf-8")

    def fake_export(run, *, sparse_experts: bool = False):
        out = Path(run) / ("adapter_sparse.gguf" if sparse_experts else "adapter.gguf")
        out.write_bytes(b"GGUF")
        return out

    api_mock = MagicMock()
    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.HfApi = lambda: api_mock
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    with patch("ruskin.export.export_gguf_lora", side_effect=fake_export) as m_export:
        push_adapter(run_dir, "hf://alice/sparse-adapter", sparse_experts=True)

    m_export.assert_called_once_with(run_dir, sparse_experts=True)
    uploaded = {call.kwargs["path_in_repo"] for call in api_mock.upload_file.call_args_list}
    assert "adapter_sparse.gguf" in uploaded


class _FakeDataset:
    def __init__(self, rows: list[dict]):
        self._rows = list(rows)
        self.shuffle_seed = None

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def shuffle(self, seed: int = 0):
        self.shuffle_seed = seed
        return self

    def select(self, indices):
        return _FakeDataset([self._rows[i] for i in indices])


@pytest.mark.parametrize(
    "spec,expected_call",
    [
        ("hf:org/ds", ("org/ds", None, "train")),
        ("hf://org/ds", ("org/ds", None, "train")),
        ("hf:org/ds@validation[:10]", ("org/ds", None, "validation[:10]")),
        ("hf://org/ds:en@test", ("org/ds", "en", "test")),
    ],
)
def test_load_hf_dataset_parsing_and_normalization(monkeypatch, spec, expected_call):
    calls = []
    sample_rows = [
        {"instruction": "Say hi", "input": "", "output": "Hello!"},
        {"prompt": "2+2?", "completion": "4"},
        {"messages": [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}]},
    ]

    def fake_load_dataset(path, name=None, split="train"):
        calls.append((path, name, split))
        return _FakeDataset(sample_rows)

    fake_ds_mod = types.ModuleType("datasets")
    fake_ds_mod.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_ds_mod)

    rows = load_hf_dataset(spec, max_examples=2, seed=42)
    assert calls == [expected_call]
    assert len(rows) == 2
    assert rows[0]["messages"] == [
        {"role": "user", "content": "Say hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    assert rows[1]["messages"] == [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]
