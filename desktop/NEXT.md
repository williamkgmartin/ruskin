# Ruskin Desktop: status and next steps

Written 2026-12-31 for whoever continues on a Linux PC with an RTX 4060 that can later restart into Windows.
Read `desktop/HANDOFF.md` on the desktop branch first: it explains the design and lists the checks for a real Windows PC.

## Where things are

- The app is on `claude/nifty-cray-svack7` (`ec09a1e`), not merged. Its last CI run was green on 2026-12-27.
- That branch is 40 commits behind `main`. Merging conflicts in `CHANGELOG.md` and `ruskin/trainer.py` only. `main` already
  has the branch's trainer changes (score after the last step, `total_steps`, `eval_examples`), so take `main`'s side of
  both, then check that no changelog line was lost.
- The app installs ruskin 0.2.0 and ruskinfer 0.2.0 (`PACKAGES`, `RUSKIN`, `RUSKINFER` in `setup/src/lib.rs`). 0.2.0 does not
  log `total_steps`, so there is no percentage or time left, and short runs get no "Trained" score. 0.2.1 fixes this but is
  not on PyPI yet. Publishing is the maintainer's decision: ruskinfer first, then ruskin.

Checked 2026-12-31 in a Linux container without a GPU, on the desktop branch as it is: queue and serving tests, setup's
Rust tests and the page test pass; the Linux image builds; `Ruskin.exe` cross-compiles with mingw. That exe was never run
(`ruskin-setup.exe` crashed under Wine), and CI's MSVC build is the one to ship. No gate was run.

## 1. On Linux, with the GPU

`desktop/jobs/` is plain Linux code, so the real programs can run without Windows. Nothing here has run on a GPU yet.

Set up: merge the desktop branch into a `claude/**` branch from `main` (pushes there run the Windows CI). Use one venv with
ruskin and ruskinfer 0.2.1 from source; ruskinfer needs its extensions built, see its CLAUDE.md. Then:

```bash
export RUSKIN_BIN=/path/to/venv/bin RUSKIN_JOBS=/path/with/space/jobs   # a scratch folder, not ~/jobs
cd desktop/jobs
echo '{"kind":"train","name":"first","args":{"model":"/path/model.gguf","data":"/path/train.jsonl","steps":20}}' | python3 jobs.py add
python3 jobs.py run & python3 jobs.py list      # also: show ID, stop ID, retry ID
echo '{"model":"/path/model.gguf","name":"first","adapter":"/path/from/jobs.py/show"}' | python3 serve.py set 8000
python3 serve.py run & python3 serve.py status  # then: stop
```

`desktop/app/test/ui.js` drives the real page against this queue, but puts stand-ins for both programs in a temporary
`RUSKIN_BIN`. Its timeouts and expected texts fit the stand-ins. For the real programs write a separate script that reuses
its `backend` function; leave `ui.js` as it is.

Check, with at least 10 examples so that some are held out:

- [ ] Progress, time left, VRAM and the loss curve fill in; Base is scored first and Trained at the end
- [ ] Stop saves and Continue goes on from that step; stopping twice kills it and frees the GPU
- [ ] A run killed from outside continues when the queue starts again
- [ ] Serve the trained model: time the first and second start; Compare with base gives different answers
- [ ] After Stop, `nvidia-smi` shows the memory free; training and serving never run together
- [ ] Real failures (out of memory, wrong file, full disk) end in a message a person can act on
- [ ] What a PC with 32 GB of RAM would feel like in WSL: repeat with about half the RAM (a `systemd-run` scope with
      `MemoryMax`). This imitates the limit, not WSL itself

With `/dev/kvm`, `desktop/clean-pc/run.py windows.iso ruskin-setup.exe workdir` runs the clean Windows 11 VM here too, using
Microsoft's evaluation ISO (link in `.github/workflows/desktop.yml`). It hides virtualization from Windows because GitHub's
machines failed with it on. Trying with it on is worthwhile here: if it works, first-time WSL can be tested in one go.
The VM has no GPU.

## 2. Features proposed for the first release

Not yet approved by the maintainer. In order:

1. **Save the adapter to Windows.** The GGUF stays in the hidden distro; the page has no way to get it out.
2. **Uninstall that protects work.** It is only a command (`uninstall`) and deletes the distro with every adapter. Offer to
   save them first. There is no Start menu or "Installed apps" entry.
3. **Memory.** WSL gets half of the PC's RAM by default. `win.rs` reads the RAM size, but nothing uses it. Warn, and explain
   or offer the `.wslconfig` change: that file affects every distro, and applying it needs `wsl --shutdown`, so always ask.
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
- First-time WSL straight through. This works once per PC, so if WSL was never enabled, do it first and keep the logs
- Closing the window, sleep and restart during a long run; the SmartScreen warning

Copy `setup.log`, `events.log`, `enable-wsl.log` and `wsl-error.log` before trying again: setup overwrites some of them.

## Decisions for the maintainer

- When to publish 0.2.1 of both packages
- How to sign the exe; it can take a while to arrange
- Which features in section 2 belong in the first release
