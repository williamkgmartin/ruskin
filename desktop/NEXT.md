# Ruskin Desktop: status and next steps

Updated 2026-12-31 after testing on a Linux PC with an RTX 4060 that can later restart into Windows.
Read `desktop/HANDOFF.md` first: it explains the design and lists the checks for a real Windows PC.

## Where things are

- The app is merged into `feat/desktop-app`, which is up to date with `main` as of 2026-12-31. It is not merged into `main`.
- The app installs ruskin 0.2.0 and ruskinfer 0.2.0 (`PACKAGES`, `RUSKIN`, `RUSKINFER` in `setup/src/lib.rs`). 0.2.0 does not
  log `total_steps`, so there is no percentage or time left, and short runs get no "Trained" score. 0.2.1 fixes this but is
  not on PyPI yet. Publishing is the maintainer's decision: ruskinfer first, then ruskin.
- **ruskinfer 0.2.1 should not be tagged without `fix/lending-probe-race`** (branch in the ruskinfer repo). Without it a start
  can stop with "CUDA error: an illegal memory access was encountered". 0.2.0 does not have this code.

## 1. On Linux, with the GPU: done 2026-12-31

RTX 4060 Laptop (8 GB), 32 GB RAM, Qwen4-35B-A3B UD-IQ4_XS, ruskin and ruskinfer 0.2.1 from source, jobs limited to 25 GB of RAM.
`app/test/gpu.js` repeats the main path through the real page in about 5 minutes; its first lines say how to start it.

- [x] Progress, time left, VRAM and the loss curve fill in; Base is scored first and Trained at the end (0.65, then 0.42 after 12 steps)
- [x] Stop saves and Continue goes on from that step; stopping twice kills it and frees the GPU. Also while still loading
- [x] A run killed from outside continues when the queue starts again, from its last checkpoint
- [x] Serve the trained model: 62 s the first time, 35 s after that. Compare with base gives different answers
- [x] After Stop the GPU is empty (4.7 s); training and serving never run together
- [x] Real failures end in a message a person can act on
- [x] With 16 GB of RAM: trains at 616 tokens/s (about 870 with 25 GB), reading experts from the SSD, and serves. With 8 GB (WSL on
      a 16 GB PC) this model does not train, and the message says so; it does serve
- [x] The released 0.2.0 serves on a system without `nvcc`, `ninja` and `g++`, like the app's distro: 76 s, then 57 s

- [x] First-time WSL in one go: `clean-pc/run.py ... --virtualization` installs Windows 11 in a VM that never had WSL, and setup asks
      once, restarts, continues by itself, starts Linux and installs everything. 12 of 12 checks in 18 minutes, 25 GB of disk. No GPU
      in the VM. Microsoft's "Welcome to Windows Subsystem for Linux" window opens behind setup

Fixed on the way, each with a test:

- Serving any model by name (every model in the list, and Chat on a job trained from one) failed: RuskInfer takes files only
- No question was ever shown: deleting a job, or stopping serving for a training, went ahead at once. Tauri's `confirm()` gives a
  promise, which counts as a yes. The page now waits for the dialog plugin, and `windows.js` presses the buttons of the real dialog
- "Off" came about 4 s before the engine had given its memory back, and training started in that time
- A full disk stopped the queue itself and left the job marked as running
- Error messages for no GPU memory, too little RAM, a full disk, no internet and a wrong model name

Not done, or not covered:

- The other two listed models, and a real model download from inside the app
- `ruskin serve --model owner/repo:quant` has the same gap on the command line; only the app is fixed
- While a model loads, the page says "loading" without a percentage: RuskInfer reported no progress for this GGUF
- Chrome 142 and later ask before a page may reach a server on the same PC. The app's window did not in CI (2026-12-31). If a later
  WebView2 does, Chat would say "No answer from the model."

## 2. Features proposed for the first release

Only number 3 is approved by the maintainer. In order:

1. **Save the adapter to Windows.** The GGUF stays in the hidden distro; the page has no way to get it out.
2. **Uninstall that protects work.** It is only a command (`uninstall`) and deletes the distro with every adapter. Offer to
   save them first. There is no Start menu or "Installed apps" entry.
3. **Memory (done).** A slider on Train and Serve sets WSL's `memory=` in `.wslconfig`, up to the PC's RAM minus 4 GB. It asks first,
   names the distros a restart of WSL closes, changes only that line, keeps the first version as `.wslconfig.before-ruskin`, and
   puts the old file back if Linux does not start. Uninstall leaves the limit as it is.
4. **Disk and models.** Setup asks for 12 GB; the listed models are 16 to 78 GB. Check before a download, show what is
   stored, allow deleting. Deleting inside WSL does not by itself shrink its disk file on Windows. A model on `C:\` is read
   through a slow path: say so, or copy it in.
5. **Save diagnostics.** One file with the setup, job and serving logs and the `check` output, without the user's data.
6. **Hardware limits.** `check.rs` looks at the driver version only, not at GPU generation (Turing or newer) or VRAM.
7. **Estimate before training.** `ruskin plan --json` has the numbers but needs the model downloaded first.

Later: update notice, sample dataset, saved chats, Hugging Face upload, multi-GPU.

## 3. After restarting into Windows

Push first: a Linux session ends with the restart. Download the `Ruskin` artifact of the latest green Desktop run, then
follow "Not verified: needs a real PC" in `HANDOFF.md`. Only Windows can show:

- CUDA in WSL, its limit on pinned memory, and training speed there compared with Linux on the same PC
- First-time WSL with a GPU. It passed in a VM without one. This works once per PC, so if WSL was never enabled, do it first and keep the logs
- Whether Windows opens the permission question in front of the app. On GitHub's slow VM it once only blinked in the taskbar
  (`clean-pc` job, 2026-12-31), so that job can fail without a fault in setup. The app's text points to the shield
- Windows itself with the memory slider at its end: a browser open, a long run, pinned memory
- Closing the window, sleep and restart during a long run; the SmartScreen warning

Copy `setup.log`, `events.log`, `enable-wsl.log` and `wsl-error.log` before trying again: setup overwrites some of them.

## Decisions for the maintainer

- When to publish 0.2.1 of both packages
- How to sign the exe; it can take a while to arrange
- Which features in section 2 belong in the first release
