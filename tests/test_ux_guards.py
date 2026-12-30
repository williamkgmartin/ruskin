"""CPU-only UX, CLI validation, and cgroup regression tests for ruskin."""
from __future__ import annotations

from pathlib import Path

import pytest

from ruskin.cli import main as cli_main
from ruskin.export import export_gguf_lora
from ruskin.hf_hub import push_adapter
from ruskin.sample import run_sample
from ruskin.trainer import TrainConfig, _validate_train_config


def test_cli_turbo_preset_gives_helpful_retirement_error(capsys):
    with pytest.raises(SystemExit) as ei:
        cli_main(["train", "--model", "m.gguf", "--data", "d.jsonl", "--out", "o", "--preset", "turbo"])
    assert ei.value.code == 1
    err = capsys.readouterr().err
    assert "--preset fast" in err
    assert "--prefix-cache-layer" in err


def test_validate_train_config_rejects_bad_hparams_and_missing_data(tmp_path):
    data = tmp_path / "train.jsonl"
    data.write_text('{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}\n')

    with pytest.raises(ValueError, match="--rank"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(data), out=str(tmp_path / "o"), rank=0))
    with pytest.raises(ValueError, match="--lr"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(data), out=str(tmp_path / "o"), lr=-1e-4))
    with pytest.raises(ValueError, match="--max-len"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(data), out=str(tmp_path / "o"), max_len=0))
    with pytest.raises(ValueError, match="--sel-bp"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(data), out=str(tmp_path / "o"), sel_bp=0.0))
    with pytest.raises(ValueError, match="--preset fast"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(data), out=str(tmp_path / "o"), preset="turbo"))
    with pytest.raises(FileNotFoundError, match="Training dataset file not found"):
        _validate_train_config(TrainConfig(model="m.gguf", data=str(tmp_path / "missing.jsonl"), out=str(tmp_path / "o")))
    with pytest.raises(FileNotFoundError, match="Eval dataset file not found"):
        _validate_train_config(
            TrainConfig(model="m.gguf", data=str(data), eval_data=str(tmp_path / "missing_eval.jsonl"), out=str(tmp_path / "o"))
        )


def test_missing_run_dir_errors_are_clear(tmp_path):
    missing = tmp_path / "does_not_exist"
    empty = tmp_path / "empty_run"
    empty.mkdir()

    with pytest.raises(FileNotFoundError, match="Run directory not found"):
        export_gguf_lora(missing)
    with pytest.raises(FileNotFoundError, match="missing args.json"):
        export_gguf_lora(empty)

    with pytest.raises(FileNotFoundError, match="Run directory not found"):
        run_sample(missing, "hello")
    with pytest.raises(FileNotFoundError, match="missing args.json"):
        run_sample(empty, "hello")

    with pytest.raises(FileNotFoundError, match="Run directory not found"):
        push_adapter(missing, "user/repo")
    with pytest.raises(FileNotFoundError, match="missing args.json"):
        push_adapter(empty, "user/repo")


def test_read_cgroup_memory_walks_hierarchy(tmp_path, monkeypatch):
    """Verify cgroup v2 walker finds a systemd-style descendant scope memory.max."""
    from ruskin import _env

    fake_root = tmp_path / "cgroup"
    scope = fake_root / "user.slice" / "app.slice" / "run-test.scope"
    scope.mkdir(parents=True)
    (fake_root / "memory.max").write_text("max\n")
    (fake_root / "user.slice" / "memory.max").write_text("max\n")
    (fake_root / "user.slice" / "app.slice" / "memory.max").write_text(str(24 * (1 << 30)) + "\n")
    (fake_root / "user.slice" / "app.slice" / "memory.current").write_text(str(2 * (1 << 30)) + "\n")
    (scope / "memory.max").write_text(str(16 * (1 << 30)) + "\n")
    (scope / "memory.current").write_text(str(1 * (1 << 30)) + "\n")

    orig_read_text = Path.read_text

    def fake_read_text(self: Path, *a, **kw):
        s = str(self)
        if s == "/proc/self/cgroup":
            return "0::/user.slice/app.slice/run-test.scope\n"
        if s.startswith("/sys/fs/cgroup"):
            mapped = fake_root / s[len("/sys/fs/cgroup"):].lstrip("/")
            return orig_read_text(mapped, *a, **kw)
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    lim, cur = _env.read_cgroup_memory_bytes()
    assert lim == 16 * (1 << 30)
    assert cur == 1 * (1 << 30)


@pytest.mark.parametrize("pre", ["", "total_"])
def test_cgroup_file_cache_does_not_count_as_used(tmp_path, pre):
    """A model just downloaded fills the container's page cache; training must still see that RAM as available."""
    from ruskin import _env

    gib = 1 << 30
    (tmp_path / "memory.max").write_text(f"{30 * gib}\n")
    (tmp_path / "memory.current").write_text(f"{27 * gib}\n")
    pair = (tmp_path / "memory.max", tmp_path / "memory.current")
    assert _env._read_cgroup_pair(*pair) == (30 * gib, 27 * gib)  # no memory.stat: as reported
    (tmp_path / "memory.stat").write_text(f"anon {gib}\nfile {25 * gib}\nshmem {2 * gib}\nactive_file 0\ninactive_file 0\n"
                                          f"{pre}inactive_file {20 * gib}\n{pre}active_file {3 * gib}\n")
    assert _env._read_cgroup_pair(*pair) == (30 * gib, 4 * gib)  # shared memory stays used
