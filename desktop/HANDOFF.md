# Ruskin Desktop: handoff to a real Windows PC

`Ruskin.exe` is the whole app: setup, Train, Serve and Chat in one file. It installs Ruskin and RuskInfer into a private WSL
distro called `RuskinDesktop`. Get it from the `Ruskin` artifact of the latest green run of
[Desktop](https://github.com/williamkgmartin/ruskin/actions/workflows/desktop.yml).

## How it fits together

- `app/`: the window (Tauri). Every action runs the same exe with setup's arguments.
- `setup/`: installs, and passes commands into the distro.
- `jobs/`: runs inside the distro, standard library only. `jobs.py` is the training queue; `serve.py` serves one model.
  Both take the same lock, so training and serving never share the GPU. A new kind of job is one more entry in `KINDS`.
- Chat talks straight to RuskInfer at `http://127.0.0.1:8000/v1`, the address other programs use.
  It turns thinking off unless asked, because training renders examples that way.

## Checked by CI on Windows, without a GPU

- WSL present: no administrator and no restart. WSL missing: Microsoft's signed MSI is installed
- Killed downloads, half-finished imports, repeat installs, folders with spaces, CUDA 12 and 13 packages, uninstall
- A Windows 11 VM that never had WSL: one permission prompt, restart, and setup continues by itself
- The real window: install, dataset check, a queued job that fails with "CUDA GPU not detected", reopening
- Serve and Chat with a stand-in for RuskInfer (`jobs/fake_ruskinfer.py`), including 75 s with the window closed

## Not verified: needs a real PC

Leave other WSL distros alone: never run `wsl --shutdown`, `wsl --uninstall` or `wsl --unregister` on anything but `RuskinDesktop`.

1. **GPU.** Open `Ruskin.exe`, install. `setup.log` in the chosen folder must say `cuda True`.
2. **Train.** A small dataset of at least 10 examples. The held-out table must fill in Base first and Trained at the end.
   Stop and Continue once. Trained at the end needs the unreleased trainer fix; 0.2.0 only scores every 50 steps.
3. **Serve and Chat.** Press Chat on the finished job. Time the first and second start. Compare with base must differ.
   Stop, then check with `nvidia-smi` that the memory is free.
4. **Queue against serving.** Start training while serving: it asks, stops serving, then trains.
5. **First-time WSL straight through to Linux.** Both halves pass, but never on one machine. Needs a PC where WSL was never
   enabled. `events.log` must end with `{"done":true}`. If not, see `wsl-error.log` and `enable-wsl.log`.

## Before release

- Release Ruskin with the trainer fix and raise the versions in `setup/src/lib.rs` (`PACKAGES`, `RUSKIN`)
- Sign the exe. Unsigned, Windows shows "Windows protected your PC" and "Publisher: Unknown"

## Known gaps

- One CI run hung for 25 minutes in the "Someone else's distro" step. Calls to wsl.exe now have time limits and it has not
  come back, but the cause is not proven. The package step itself still has no stall limit.
- Installing with a different `--dir` while the distro exists reuses the old location and writes logs to the new one.
- Python dependencies are not locked: a new upstream release can change what users get.
- No time or download estimate before training starts.
