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

## Unsloth's settings

We tuned Unsloth with its own options and kept the fastest: its padding-free packing, layer-major training with
one batch of 8 rows per step, `adamw_8bit`, its compiled Mamba/attention kernels, and `UNSLOTH_FROZEN_TABLE_READER=pread`. For 4-bit,
`offload_layers=6` beat its automatic choice; for 8-bit, the automatic choice was best. No Unsloth code is patched (`--stock`).

Two things to know:

- Qwen4's linear-attention input is one matrix in the GGUF and two in Unsloth. We tie the two LoRA A matrices so both engines train
  the same adapter and one evaluator can score it.
- Unsloth's 8-bit speed rises during a run, so a longer run would narrow the gap somewhat. `log.jsonl` has every step.

## Ruskin's settings

Only the preset is chosen. `standard` runs every routed expert at the GGUF's own precision. To fit, it may store the activations
kept for the backward pass in 8 or 4 bits, which makes gradients slightly approximate. `fast` also skips some experts.

## Files

| File | Use |
|---|---|
| `prepare_data.py`, `make_plan.py` | Build the data and the step plan; checksums confirm they match ours |
| `run_ruskin.py`, `run_unsloth.py` | Train one engine on the plan |
| `score.py`, `unsloth_to_ruskin.py` | Score all adapters with one evaluator |
| `evict.py`, `snap_times.py` | Empty the page cache; record when each adapter was saved |
| `plot_launch.py` | Draw the charts |
| `results/` | Per-step logs, save times and scores of the published runs |
