# Head-to-head on a Colab L4: Ruskin and Unsloth

Fine-tuning Qwen4-35B-A3B with LoRA on ChemProt (sort a sentence's chemical-protein pair into one of six relation labels),
on one Colab L4: 22 GB of GPU memory, 53 GB of RAM. Three seeds per engine.

## Reproduce

```bash
git clone https://github.com/williamkgmartin/ruskin && cd ruskin/benchmarks/head_to_head
./setup_l4.sh                                    # both engines, both GGUFs (about 90 GB), data, step plan
for s in 0 1 2; do ./run_l4.sh q8 $s; ./run_l4.sh q4 $s; done
/content/h2h/ruskin/bin/python plot_launch.py q8 /content/h2h/results plots/q8
/content/h2h/ruskin/bin/python plot_launch.py q4 /content/h2h/results plots/q4
```

`setup_l4.sh` pins the versions we measured: Unsloth GitHub main at `a0175ec` (Dec 22, 2026), its zoo at `4263ac9`,
transformers 5.27.0, trl 1.15.0, torch 2.14.1+cu130. The published Ruskin runs used commit `d618534`; there the `standard`
preset was still called `exact`.

## What is the same for both engines

- **The model file.** Both train on the same GGUF: `UD-IQ4_XS` for 4-bit, `Q8_0` for 8-bit.
- **The data.** `make_plan.py` tokenizes every example once and fixes which examples go into each step: about 7,400 tokens
  per step, 80 steps. Both engines read that plan, so they see the same tokens, loss masks and order.
- **The training recipe.** LoRA rank 16, alpha 32, on the same layers; AdamW without weight decay, learning rate 2e-4, 10 warm-up
  steps, then cosine; gradient clipping at 1.0; loss averaged over the tokens of the step.
- **The score.** After training, `score.py` loads every adapter on the same GGUF and scores it on 2,048 examples from ChemProt's
  test split. Accuracy is the share of examples whose whole answer is the model's top choice.
- **The clock.** It starts with the process and includes model load, compilation, every step and saving the adapters. The page
  cache is emptied first. Neither engine evaluates during training.

## Results

Mean of three seeds, with the lowest and highest seed in brackets. Speed is tokens divided by step time over steps 11–80.

| GGUF | Engine | Time for 80 steps (min) | Speed (tok/s) | Held-out loss | Accuracy (%) |
|---|---|---:|---:|---:|---:|
| 4-bit | *(base model)* | — | — | 0.3226 | 52.0 |
| | Ruskin `standard` | 10.1 (9.9–10.2) | 1,266 (1,264–1,268) | 0.0809 (0.0791–0.0828) | 84.6 (84.4–85.0) |
| | Unsloth | 17.1 (16.2–17.7) | 776 (750–812) | 0.0840 (0.0796–0.0867) | 84.2 (83.6–85.2) |
| 8-bit | *(base model)* | — | — | 0.3505 | 51.5 |
| | Ruskin `standard` | 13.7 (13.5–14.0) | 1,136 (1,136–1,137) | 0.0827 (0.0800–0.0866) | 84.4 (84.1–84.7) |
| | Ruskin `fast` | 12.1 (11.9–12.6) | 1,373 (1,332–1,398) | 0.0877 (0.0845–0.0928) | 83.6 (81.8–85.3) |
| | Unsloth | 24.1 (23.9–24.3) | 609 (604–613) | 0.0848 (0.0819–0.0901) | 84.2 (83.5–85.4) |

`standard` and Unsloth reach the same quality within the spread between seeds; `standard` gets there 1.7× (4-bit) and 1.8× (8-bit) faster.
Unsloth tends to speed up during the run: from about 757 tok/s over steps 11–20 to 834 over steps 71–80 in 4-bit, and from 521 to 700 in 8-bit.

## Unsloth's settings

We tuned Unsloth with its own options and kept the fastest: its padding-free packing, 8-row batches,
`adamw_8bit`, its compiled Mamba/attention kernels, and `UNSLOTH_FROZEN_TABLE_READER=pread`. For 4-bit,
`offload_layers=6` beat its automatic choice; for 8-bit, the automatic choice was best. No Unsloth code is patched (`--stock`).

Two things to know:

- Qwen4's linear-attention input is one matrix in the GGUF and two in Unsloth. We tie the two LoRA A matrices so both engines train
  the same adapter and one evaluator can score it.
- Unsloth's layer-major mode was available but had nothing to do: it saves transfers when a step is split into several micro-batches,
  and here each step is one batch, so every offloaded layer already moves only once per pass.
- Unsloth reads part of a large lookup table from disk at each step, and every run here starts with an empty page cache. It tends to
  speed up as the table gets cached, so a longer run would narrow the gap: at its final speed Ruskin is about 1.5× (4-bit) and 1.6×
  (8-bit) faster per step. `log.jsonl` has every step. In a 24-step 4-bit test with the table already in memory, Unsloth reached
  about 915 tok/s over steps 11–24. `UNSLOTH_FROZEN_TABLE=ram` loads the table before the weights; in a full 4-bit run (seed 0)
  it gave 738 tok/s and 18.3 minutes, against 812 tok/s and 16.2 minutes without it.

## Ruskin's settings

Only the preset is chosen. `standard` runs every routed expert at the GGUF's own precision. On this GPU it stored the
activations kept for the backward pass uncompressed (BF16); on smaller GPUs it may round them to 8 or 4 bits, which makes gradients
slightly approximate. `fast` stored them in 4 bits and also skips some experts.

## Files

| File | Use |
|---|---|
| `prepare_data.py`, `make_plan.py` | Build the data and the step plan; checksums confirm they match ours |
| `run_ruskin.py`, `run_unsloth.py` | Train one engine on the plan |
| `score.py`, `unsloth_to_ruskin.py` | Score all adapters with one evaluator |
| `evict.py`, `snap_times.py` | Empty the page cache; record when each adapter was saved |
| `plot_launch.py` | Draw the charts |
| `results/` | Per-step logs, save times and scores of the published runs |
