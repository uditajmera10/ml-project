# trained_adapters: saved fine-tuned weights

These are the fine-tuned weights of the seed-42 **E1** runs (FLAN-T5-small, `google/flan-t5-small`) that are still available. Use them with **`6_try_finetuned_models.ipynb`** (in the same `notebooks_final/` folder) to test the models on your own input.

Each `.pt` file is a torch file holding a dict with three keys:

- `method`: the method key, e.g. `"lora"`;
- `hp`: the settings used (rank, alpha, learning rate, seed, and for SimplexLoRA the per-layer ranks `simplex_ranks`);
- `state`: **only the trained add-on weights** (the parameters that had `requires_grad=True`), not a copy of FLAN-T5.

## Files

Test scores are the run's logged test score from `../results/runs_final_v4.jsonl` (0–100 scale). MB = file size / 2²⁰.

| File | Dataset | Method | Learning rate | Test metric | Test score | MB |
|---|---|---|---|---|---|---|
| `E1_sentfin_adapter_lr0.0005_s42.pt` | SEntFiN | Bottleneck adapter | 0.0005 | Macro-F1 | 84.30 | 2.06 |
| `E1_sentfin_dora_lr0.001_s42.pt` | SEntFiN | DoRA | 0.001 | Macro-F1 | 81.67 | 1.44 |
| `E1_sentfin_ia3_lr0.01_s42.pt` | SEntFiN | (IA)³ | 0.01 | Macro-F1 | 81.14 | 0.16 |
| `E1_sentfin_lora_lr0.001_s42.pt` | SEntFiN | LoRA | 0.001 | Macro-F1 | 81.23 | 1.35 |
| `E1_sentfin_lora_adapter_lr0.001_s42.pt` | SEntFiN | LoRA + Adapter | 0.001 | Macro-F1 | 84.42 | 3.40 |
| `E1_sentfin_lora_ah_lr0.002_s42.pt` | SEntFiN | LoRA (AdapterHub control) | 0.002 | Macro-F1 | 83.64 | 1.35 |
| `E1_sentfin_lora_prefix_lr0.001_s42.pt` | SEntFiN | LoRA + Prefix | 0.001 | Macro-F1 | 64.22 | 40.55 |
| `E1_sentfin_prefix_lr0.003_s42.pt` | SEntFiN | Prefix-Tuning | 0.003 | Macro-F1 | 57.77 | 12.81 |
| `E1_sentfin_prefix_ah_lr0.001_s42.pt` | SEntFiN | Prefix (AdapterHub control) | 0.001 | Macro-F1 | 69.44 | 39.20 |
| `E1_sentfin_prompt_lr0.003_s42.pt` | SEntFiN | Prompt-Tuning | 0.003 | Macro-F1 | 47.93 | 0.04 |
| `E1_sentfin_ptuning_lr0.03_s42.pt` | SEntFiN | P-Tuning | 0.03 | Macro-F1 | 71.62 | 1.30 |
| `E1_sentfin_qlora_lr0.001_s42.pt` | SEntFiN | QLoRA | 0.001 | Macro-F1 | 81.17 | 1.35 |
| `E1_sentfin_simplexlora_lr0.002_s42.pt` | SEntFiN | SimplexLoRA | 0.002 | Macro-F1 | 82.86 | 1.25 |
| `E1_dolly_lora_lr0.001_s42.pt` | Dolly | LoRA | 0.001 | Token F1 | 43.09 | 1.35 |
| `E1_dolly_lora_adapter_lr0.001_s42.pt` | Dolly | LoRA + Adapter | 0.001 | Token F1 | 46.91 | 3.40 |
| `E1_dialogsum_lora_adapter_lr0.001_s42.pt` | DialogSum | LoRA + Adapter | 0.001 | ROUGE-L | 40.03 | 3.40 |
| `E1_chebi_lora_lr0.001_s42.pt` | ChEBI-20 | LoRA | 0.001 | ROUGE-L | 26.09 | 1.35 |
| `E1_chebi_lora_adapter_lr0.001_s42.pt` | ChEBI-20 | LoRA + Adapter | 0.001 | ROUGE-L | 36.39 | 3.40 |

18 files, about 117 MB in total; the largest file is 40.55 MB.

For comparison, the zero-shot base model scored: SEntFiN Macro-F1 41.71, Dolly Token F1 25.22, DialogSum ROUGE-L 14.84, ChEBI-20 ROUGE-L 1.53.

## Which models are here, and which are missing

The project saved 59 E1 seed-42 models (one per method and dataset). 41 of them were still on disk, and all 41 matched a run with status `ok` in `runs_final_v4.jsonl` by file name. Together they were about 409 MB, over the 250 MB limit for this folder, so this folder keeps **every SEntFiN model** plus **LoRA and LoRA + Adapter** for Dolly, DialogSum and ChEBI-20 (DialogSum has no saved LoRA file, only LoRA + Adapter).

Left out to stay under 250 MB (23 files): Dolly adapter, dora, ia3, lora_ah, lora_prefix, prefix_ah, prefix (lr 0.001 and 0.003), prompt, ptuning, qlora, simplexlora; DialogSum ia3, lora_prefix, prefix (lr 0.001 and 0.003), simplexlora; ChEBI-20 lora_ah, lora_prefix, prefix_ah, prefix (lr 0.001 and 0.003), ptuning.

The other 18 saved models are no longer on disk: they were lost when the GPU pods that trained them were terminated. **The scores and predictions of every run are still kept in `results/`** (`runs_final_v4.jsonl`, tables, figures and predictions), so every reported result can still be checked.

## How to load a saved model

The easiest way is `6_try_finetuned_models.ipynb`: choose `DATASET` and `METHOD` and run it. It rebuilds each model with the project's own builders.

To load one by hand, run the setup cell of notebook 6 (which loads the shared code of notebooks 1–3 with `load_shared`), then:

```python
import torch

dataset = "sentfin"
saved = torch.load("trained_adapters/E1_sentfin_lora_lr0.001_s42.pt", map_location="cpu", weights_only=False)
method = saved["method"]

if method == "qlora" and not torch.cuda.is_available():
    # QLoRA's 4-bit base needs an NVIDIA GPU (bitsandbytes); on a CPU put the LoRA weights on the normal base.
    model = build_lora(saved["hp"])
else:
    model, _ = build_model(method, saved["hp"], init_text=INSTRUCTIONS[dataset])
load_trainable_state(model, saved["state"])
model.eval()

prompt = sentfin_prompt("ACC October-December net rises 18% to Rs 326 crore on tax benefits", "ACC")
print(generate(model, [dict(source=prompt)], DATASETS[dataset], torch.device("cpu")))
```

This is the same loading that notebook 4 uses for the speed and forgetting tests (`load_trained`). For SimplexLoRA the saved `hp` contains `simplex_ranks`, so the model is rebuilt with the trained per-layer ranks.

## Exporting ΔW for other teams

Section 6 of `6_try_finetuned_models.ipynb`, **Export ΔW for other teams**, computes and exports the weight change ΔW.

- **LoRA, QLoRA, LoRA (AdapterHub control):** ΔW = (alpha / r) · B·A for each adapted q and v matrix (48 layers).
- **SimplexLoRA:** ΔW = (alpha / r_layer) · B·A with each layer's own rank (omega = 1).
- **DoRA:** ΔW = effective merged weight − base weight.
- **LoRA + Adapter, LoRA + Prefix:** ΔW of the LoRA part only; the adapter or prefix part is an extra module and is not a weight change.
- **(IA)³:** scales activations by learned vectors l; the equivalent ΔW = W · diag(l) − W is exported.
- **Prefix-Tuning, Prompt-Tuning, P-Tuning:** no ΔW, because they learn virtual tokens and do not change W. The bottleneck adapter has no ΔW either.

The ΔW tensors use the base model's own parameter names, so the fine-tuned weight is `W_base + ΔW`.

```python
# after running notebook 6 up to section 6
export_delta_w("E1_sentfin_lora_lr0.001_s42.pt")          # -> exports/E1_sentfin_lora_lr0.001_s42_delta_w.safetensors (+ .json)
folder = export_merged_model("E1_sentfin_lora_lr0.001_s42.pt")   # -> exports/E1_sentfin_lora_lr0.001_s42_merged/
```

The other team can then either load the merged model directly:

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
model = AutoModelForSeq2SeqLM.from_pretrained("exports/E1_sentfin_lora_lr0.001_s42_merged")
tokenizer = AutoTokenizer.from_pretrained("exports/E1_sentfin_lora_lr0.001_s42_merged")
```

or rebuild it from the ΔW file and the public base model:

```python
from safetensors.torch import load_file
from transformers import AutoModelForSeq2SeqLM
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
delta = load_file("exports/E1_sentfin_lora_lr0.001_s42_delta_w.safetensors")
sd = model.state_dict()
for name, dW in delta.items():
    sd[name] += dW
model.load_state_dict(sd)
```

Everything is written to the local `exports/` folder. The notebook creates `exports/.gitignore` (which ignores everything in it), because a merged model is about 296 MB and each ΔW file about 36 MB, and nothing in `exports/` should be committed. Share the exported files directly with the other team instead.
