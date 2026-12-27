# Desktop setup: handoff to a real Windows PC

`ruskin-setup.exe` installs Ruskin and RuskInfer into a private WSL distro called `RuskinDesktop`.
There is no window yet: it prints one JSON line per step, which the GUI will draw.

Tested exe: `ruskin-setup` artifact of <https://github.com/williamkgmartin/ruskin/actions/runs/52035692831> (commit 2506b26).

## Verified on Windows Server 2025 (`.github/workflows/desktop.yml`)

- WSL present: no administrator, no restart, distro ready in about 10 s
- WSL package removed: Microsoft's signed MSI is fetched and installed, 51 s
- Full install 42 to 55 s on a data-centre connection; 6.5 GB on disk (CUDA 13), 7.3 GB (CUDA 12)
- Setup killed mid-download, half-finished import, repeat install, folder with spaces
- Uninstall removes only our distro and files
- Daemon reachable from Windows, needs its token, survives 75 s idle, reattaches, stops

## Not verified: needs a real PC

Do 1 to 3 on any NVIDIA PC. They leave existing WSL distros alone: never run `wsl --shutdown`,
`wsl --uninstall` or `wsl --unregister` on anything but `RuskinDesktop` there.

1. **Download warning.** Download the exe in Edge and double-click it. It is unsigned, so expect SmartScreen. Note what is shown.
2. **GPU.** `ruskin-setup.exe check`, then `ruskin-setup.exe install --dir D:\Ruskin`.
   `D:\Ruskin\setup.log` must say `cuda True`. Then:
   `wsl -d RuskinDesktop --exec /home/ruskin/env/bin/ruskin doctor`
3. **Chat.** Serve a model from inside the distro and call `http://127.0.0.1:8000/v1/chat/completions` from Windows:
   `wsl -d RuskinDesktop --exec /home/ruskin/env/bin/ruskin-serve <model.gguf>`. Time the first and second start.
4. **Permission and restart.** Needs a PC or VM where WSL was never enabled (a Windows 11 Hyper-V VM with nested
   virtualization works; add `--no-gpu`). Expect one UAC prompt, `{"restart":true}` and exit code 3010.
   Restart: setup must continue by itself after sign-in. Check `enable-wsl.log`. Also decline the UAC prompt once.

## Known gaps

- One CI run hung for 25 minutes in the "Someone else's distro" step. The exact command is unknown. Calls to wsl.exe now have
  time limits and four repeats passed, but the cause is not proven. The package step itself still has no stall limit.
- Installing with a different `--dir` while the distro exists reuses the old location and writes logs to the new one.
- Python dependencies are not locked: a new upstream release can change what users get.
- The exe is unsigned.
