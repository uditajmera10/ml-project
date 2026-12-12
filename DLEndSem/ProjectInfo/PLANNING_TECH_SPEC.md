# Planning Tech Spec: PEFT / LoRA End-Semester Project

**Document version:** 1.0  
**Date:** 12 December 2026  
**Team:** Aman, Jai, Udit, Mihir  
**Status:** Planning only — no implementation in this document  

**Source materials:** `PEFT_LoRA_Project_Brief.pdf`, `peft-project-slides.pptx`, `BERT_Fine_tuning.ipynb` (professor reference)

---

## 1. Executive Summary

This project systematically compares **parameter-efficient fine-tuning (PEFT)** methods against a frozen **FLAN-T5-small** (~77M) backbone on **three shared NLP tasks** (sentiment, information extraction, summarization), plus a **fourth biomedical QA dataset** chosen to surface conditions where **LoRA is expected to be comparatively inefficient** relative to fuller adaptation.

The experimental core follows the team slides: **five tracks** per dataset — zero-shot baseline, **LoRA**, **QLoRA**, **Prefix-Tuning**, and **SimplexLoRA** — with validation-based hyperparameter selection and consistent logging of **task metrics**, **trainable parameter counts**, **peak GPU memory**, and **wall-clock training time**.

The brief additionally requires **three research paper analyses**, **theoretical comparison** of adaptation techniques, a **reproducible implementation architecture**, and **individual member contributions**. This spec maps those deliverables to concrete engineering and evaluation decisions without writing training code.

**Reference implementation pattern** (from course notebook): Hugging Face `datasets` → tokenization / formatting → fresh model load per experiment → `Trainer` + `TrainingArguments` → `compute_metrics` → aggregated results table — extended from BERT sequence-classification (SST-2) to FLAN-T5 seq2seq generation with PEFT.

---

## 2. Project Objectives & Deliverables

### 2.1 Primary objective (from brief)

Understand how large pretrained language models can be adapted to new tasks and domains under **limited compute**, by exploring PEFT (emphasis on **LoRA** and **Prefix-Tuning**), comparing methods fairly, and documenting trade-offs in performance, memory, and training cost.

### 2.2 Deliverables mapped to brief

| Brief deliverable | Initial eval (slides: 21 Nov 2026) | This spec’s concrete output |
|-------------------|--------------------------------------|-----------------------------|
| Three detailed research paper analyses | Yes | Papers: Hu et al. (LoRA), Li & Liang (Prefix-Tuning), Dettmers et al. (QLoRA); optional fourth write-up on Shalygin et al. (SimplexLoRA) if implemented |
| Dataset selection and justification | Yes | §7 — three primary + PubMedQA (LoRA-weak case) |
| Theoretical comparison of adaptation techniques | Yes | §4, §16 appendix |
| Proposed architecture and implementation plan | Yes | §11 |
| Individual contributions and evaluation methodology | Yes | §12, §10 |

### 2.3 Exploratory contributions (from brief — prioritize subset)

| Theme | Planned coverage in experiments |
|-------|--------------------------------|
| LoRA vs Prefix-Tuning vs (optional) full FT | All datasets; full FT only if feasible on T4 for smallest task |
| LoRA rank vs performance / memory | LoRA r ∈ {4, 8, 16}; QLoRA at matched rank |
| Extremely limited training data | Ablation: 10% / 25% train subsample on PhraseBank and PubMedQA |
| Combining PEFT techniques | Out of scope unless time permits (§3) |
| Performance vs trainable parameters | Logged for every run |
| Quantization (QLoRA) | Dedicated track on all datasets |
| Domain generalization / catastrophic forgetting | PubMedQA as domain-shift probe; optional pre/post eval on PhraseBank after biomedical FT |

---

## 3. Scope & Out of Scope

### 3.1 In scope

- Single backbone: `google/flan-t5-small` (encoder–decoder, instruction-tuned T5).
- Five methods: **Zero-shot**, **LoRA**, **QLoRA**, **Prefix-Tuning**, **SimplexLoRA**.
- Three primary datasets + **PubMedQA** as domain-shift / LoRA-efficiency challenge set.
- Unified input template: **instruction + source text** → **target string** (generation).
- Metrics per task; hyperparameter selection on **validation** only.
- Artifact storage: adapters, configs, metrics JSON, optional merged weights for LoRA.
- Professor-style code organization: modular runners, `Trainer`, PEFT / bitsandbytes integration.

### 3.2 Out of scope (unless explicitly added later)

- Full fine-tuning of entire FLAN-T5 on DialogSum (VRAM / time risk) — optional baseline on PhraseBank only.
- Training or hosting models > 1B parameters.
- Prompt-Tuning, P-Tuning, AdapterHub (covered theoretically; not all eight brief techniques will be implemented).
- Production deployment, RLHF, or multi-task adapter fusion.
- SimplexLoRA custom CUDA kernels — use reference repo or faithful reimplementation in PyTorch/PEFT.
- Clinical use of biomedical models (research / coursework only).

---

## 4. Techniques Overview & Selection Rationale

### 4.1 Techniques mentioned in course brief (8)

| Technique | Implement? | Rationale |
|-----------|------------|-----------|
| Full fine-tuning | Optional baseline | Ground truth for adaptation capacity; feasible on PhraseBank (~4.8k); risky on DialogSum |
| PEFT (umbrella) | Yes | Project theme |
| LoRA | Yes | Core method; team slides; strong HF/PEFT support |
| QLoRA | Yes | Memory story; pairs with LoRA rank matching |
| Prefix-Tuning | Yes | Contrasts with weight-update methods; decoder prefix on T5 |
| Prompt-Tuning | No (impl) | Theoretically compare vs Prefix in report |
| P-Tuning | No (impl) | Same |
| Adapter-based FT | No (impl) | Professor notebook covers adapters on BERT; cite in theory section |

### 4.2 Team-selected methods (slides)

| Method | Mechanism on FLAN-T5-small | Why included |
|--------|----------------------------|--------------|
| **Zero-shot** | Frozen weights, task prompts only | Lower bound; no trainable params |
| **LoRA** | Low-rank ΔW on selected projections | Default PEFT; rank sweep |
| **QLoRA** | 4-bit NF4 frozen base + LoRA | Isolate quantization vs full-precision LoRA |
| **Prefix-Tuning** | Trainable K/V prefix tokens in decoder | Steers attention without weight merge |
| **SimplexLoRA** | Learn per-adapter ranks under fixed budget | Tests whether big-model findings transfer to 77M |

### 4.3 Selection principles

1. **Fair comparison:** Same data splits, prompts, decoding, seeds, and evaluation scripts across methods.
2. **Encoder–decoder fit:** FLAN-T5 already expects instruction-following text; aligns with Dolly and custom prompts for PhraseBank / DialogSum / PubMedQA.
3. **Course alignment:** Extend notebook patterns (`peft`, `Trainer`, parameter counting) rather than bespoke training loops.
4. **Compute realism:** Target **Colab T4 (16 GB)** as minimum; design so DialogSum uses gradient checkpointing and modest max length.

---

## 5. Research Papers Plan

Each analysis must cover: **motivation**, **problem statement**, **method / architecture**, **mathematical formulation**, **experiments**, **datasets**, **results vs baselines**, **limitations**, and **ideas reusable in this project**.

### 5.1 Paper 1 — LoRA (required)

- **Citation:** Hu, J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685.
- **Focus:** Low-rank decomposition ΔW = BA, scaling α/r, targeting attention projections, merge at inference.
- **Link to project:** Rank sweep {4,8,16}, Q/V modules on T5, parameter budget formulas in §16.

### 5.2 Paper 2 — Prefix-Tuning (required)

- **Citation:** Li, X. L., & Liang, P. (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* ACL 2021. arXiv:2101.00190.
- **Focus:** Virtual prefix tokens per layer; only prefix trainable; comparison to full FT and prompt-tuning.
- **Link to project:** Decoder prefix length tuning; stability notes on summarization (slides).

### 5.3 Paper 3 — QLoRA (required)

- **Citation:** Dettmers, T., et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. arXiv:2305.14314.
- **Focus:** NF4, double quantization, paged optimizers; quality vs full-precision FT.
- **Link to project:** 4-bit backbone + matched LoRA config; memory logging.

### 5.4 Paper 4 — SimplexLoRA (strongly recommended if implemented)

- **Citation:** Shalygin, I., et al. (2026). *SimplexLoRA: Dynamic Rank Updating via Alternating Minimization with Simplex Projection.* EMNLP 2026 Findings. arXiv:2610.37206.
- **Focus:** Simplex-constrained adapter weights; warm-up phases; rank reallocation at fixed budget.
- **Link to project:** K=5 repetitions, ~5% of training for search (per slides); validate on 77M model.

### 5.5 Distribution across team (suggestion)

| Member | Paper lead | Experiment lead (suggestion) |
|--------|------------|------------------------------|
| Aman | LoRA (Hu) | LoRA + rank ablations |
| Jai | Prefix-Tuning (Li & Liang) | Prefix-Tuning + prompt design |
| Udit | QLoRA (Dettmers) | QLoRA + memory benchmarks |
| Mihir | SimplexLoRA (Shalygin) | SimplexLoRA + PubMedQA domain study |

Adjust to match actual assignments; **each member must own at least one experiment** per brief.

---

## 6. Model & Infrastructure

### 6.1 Backbone

| Property | Value |
|----------|--------|
| Model ID | `google/flan-t5-small` |
| Parameters | ~77M (encoder–decoder) |
| Task API | `AutoModelForSeq2SeqLM` + seq2seq generation |
| Precision (default track) | FP16 or FP32 (match notebook: GPU-friendly FP16 when stable) |
| QLoRA track | 4-bit NF4 via `bitsandbytes`, compute in fp16/bf16 |

### 6.2 Hardware assumptions

| Environment | GPU | Notes |
|-------------|-----|--------|
| Primary dev | Colab T4 16 GB | Batch size 4–8, grad accumulation 2–4 |
| Stretch | A100 40 GB | Larger batch, longer DialogSum sequences |
| CPU-only | Not supported for QLoRA training | Zero-shot / tiny smoke tests only |

### 6.3 Software stack (target versions)

Pin in `requirements.txt` at implementation time:

| Package | Role |
|---------|------|
| `transformers` ≥ 4.40 | FLAN-T5, Trainer, generation |
| `datasets` | HF dataset loaders |
| `accelerate` | Multi-GPU / mixed precision |
| `peft` ≥ 0.10 | LoRA, Prefix-Tuning, QLoRA prep |
| `bitsandbytes` | 4-bit quantization (QLoRA) |
| `torch` ≥ 2.1 | Training |
| `evaluate` / `rouge-score` | ROUGE-L |
| `scikit-learn` | Macro-F1 |
| `pandas`, `matplotlib` | Results tables / plots (notebook parity) |

**Optional:** `trl` for seq2seq helpers; SimplexLoRA reference code from [brain-lab-research/SimplexLoRA](https://github.com/brain-lab-research/SimplexLoRA).

### 6.4 Reproducibility

- Global seed: `42` (match professor notebook).
- Log: library versions, commit hash, GPU name, `torch.cuda.max_memory_allocated()` peak per run.
- One **fresh** adapter initialization per (dataset, method, hyperparam) run — do not continue from another method’s weights.

---

## 7. Datasets

### 7.1 Shared formatting convention

All tasks use **text-to-text** formulation compatible with FLAN-T5:

```
input_text  = "{instruction}\n\n{source}"
target_text = "{expected_output}"
```

Tokenization: `AutoTokenizer.from_pretrained("google/flan-t5-small")`; truncate inputs per dataset max length; targets padded in collator.

---

### 7.2 Dataset A — Financial PhraseBank (primary)

| Field | Detail |
|-------|--------|
| HF / source | `financial_phrasebank`, `sentences_allagree` (or team-agreed subset; ～2,264 sentences all-agree) — slides cite 4,846 with 3-class sentiment |
| Task | 3-way financial sentiment: positive / neutral / negative |
| Splits | Stratified 80/10/10 or use provided fold; **fix split seed** and share `split.json` in repo |
| Metric | **Macro-F1** (equal weight per class) |
| Why appropriate | Short text, clear labels, domain-specific language; tests classification via generation (“positive”) |

**Instruction template (example):**

```
Classify the sentiment of the following financial news sentence as positive, neutral, or negative.
```

**Source:** `{sentence}`  
**Target:** `{label}` (lowercase string matching gold)

---

### 7.3 Dataset B — Dolly 15K — information extraction subset (primary)

| Field | Detail |
|-------|--------|
| HF / source | `databricks/databricks-dolly-15k` |
| Task filter | `information_extraction` category only (fact / span extraction from context) |
| Splits | Fixed train/val/test after filter; document counts in README |
| Metric | **Token F1** (and optional **exact match**) on normalized answer string |
| Why appropriate | Instruction following + structured extraction; complements sentiment and summarization |

**Instruction template:** Use Dolly `instruction` field when present; else:

```
Extract the answer to the question from the context. Reply with only the answer span.
```

**Source:** `context` + `question` (if available in row)  
**Target:** Dolly `response`

---

### 7.4 Dataset C — DialogSum (primary)

| Field | Detail |
|-------|--------|
| HF / source | `knkarthick/dialogsum` (or official DialogSum HF mirror) |
| Size | 13,460 dialogues (slides: 12,460 / 500 / 500 train/dev/test) |
| Task | Abstractive dialogue summarization |
| Metric | **ROUGE-L** (primary); report ROUGE-1 optionally |
| Why appropriate | Longer inputs, generation-heavy; stresses context length and prefix/Lora on decoder |

**Instruction template:**

```
Summarize the following conversation in a few sentences.
```

**Source:** `{dialogue}`  
**Target:** `{summary}`

**Preprocessing notes:** Truncate dialogue to `max_source_length` (e.g. 512–1024 tokens); monitor truncation rate on dev.

---

### 7.5 Dataset D — PubMedQA (LoRA-inefficiency / domain-shift probe)

**User intent (“like Dmed”):** A **medical / biomedical** setting where LoRA is **not expected to be the most efficient or effective** adaptation strategy on a **general-domain** small model.

#### 7.5.1 Dataset details

| Field | Detail |
|-------|--------|
| HF ID | `qiaojin/PubMedQA` |
| Config | **`pqa_labeled`** — 1,000 expert-labeled instances (official benchmark subset) |
| Citation | Jin et al. (2019), EMNLP-IJCNLP |
| Task | Biomedical research QA: given abstract contexts + question, answer **yes** / **no** / **maybe** |
| Optional train expansion | `pqa_artificial` (211k) for **training only** if team needs volume — **never** mix into official 1k labeled test protocol without documenting leakage rules |
| Metric | **Macro-F1** on {yes, no, maybe}; **accuracy** secondary |
| Splits | Stratified 70/15/15 on `pqa_labeled` with fixed seed, OR official 500-question test holdout from [pubmedqa GitHub](https://github.com/pubmedqa/pubmedqa) if reproduced |

**Instruction template:**

```
You are a biomedical research assistant. Read the abstract contexts and answer the research question with exactly one word: yes, no, or maybe.
```

**Source:**

```
Question: {question}

Abstract:
{joined context sentences from context.contexts}
```

**Target:** `{final_decision}` (lowercase)

#### 7.5.2 Why LoRA may underperform or be “inefficient” here

Document these hypotheses in the final report with empirical validation:

1. **Extreme domain shift:** FLAN-T5-small is instruction-tuned on general web tasks, not PubMed. Low-rank updates on attention layers **do not update embeddings**; biomedical terms (MeSH, chemical names, rare tokens) remain poorly represented in frozen representations (see vocabulary adaptation literature: ACL 2025 Findings on high-OOV medical summarization; MEDVOC, arXiv:2405.04163).

2. **High-rank / full-representation need:** Med42 (arXiv:2404.14779) reports **full-parameter fine-tuning outperforms LoRA on a majority of medical LLM benchmarks** — suggesting clinical/biomedical tasks often need broader weight updates than a small-rank adapter provides.

3. **Low-rank capacity ceiling:** Clinical transformer work (npj Health Systems, 2026) notes rank-16 LoRA adapters failed to capture **long-tailed, sparse signals** in rare-event clinical prediction versus full fine-tuning — analogous risk for nuanced yes/no/maybe reasoning over quantitative claims in abstracts.

4. **Reasoning depth:** PubMedQA requires reasoning over **numeric and methodological** content in abstracts; prefix-only steering or very low rank may trail **full FT** or **higher-rank / embedding-involved** adaptation.

5. **Practical “inefficiency”:** On this domain, teams may need **higher rank**, **more modules** (e.g. `q,k,v,o,wi_0,wi_1,wo` as in public FLAN-T5-PubMedQA LoRA checkpoints), or **QLoRA** just to fit training — yielding **diminishing returns per trainable parameter** vs gains on PhraseBank/Dolly.

**Comparison strategy:** On PubMedQA, prominently compare **LoRA (best rank)** vs **Prefix-Tuning** vs **optional full FT** and report **accuracy/F1 gain per million trainable parameters**. Expect LoRA to improve over zero-shot but **plateau below full FT** or show **poor parameter efficiency** if hypotheses hold.

#### 7.5.3 Alternative fourth dataset (backup)

| Dataset | HF | LoRA-weak rationale |
|---------|-----|---------------------|
| MedQA-USMLE (`nnilayy/medqa-usmle` or `bigbio/med_qa`) | 4-option USMLE QA | Multi-hop clinical reasoning; embedding/vocabulary gap |
| BioASQ | Factoid QA | Requires retrieval + domain lexicon |

**Recommendation:** **PubMedQA `pqa_labeled`** — manageable size on T4, clear 3-way metric, strong citations, direct “medical” alignment with user request.

---

## 8. Experiment Design

### 8.1 Experiment matrix

**Core (team slides):** 3 datasets × 5 tracks = **15 runs** (after hyperparam selection, more training jobs for rank sweep).

**Extended (this spec):** Add PubMedQA → **20 primary combinations**, plus ablations:

| Ablation ID | Description |
|-------------|-------------|
| A1 | LoRA rank ∈ {4, 8, 16} on all datasets |
| A2 | Training data 10% / 25% on PhraseBank + PubMedQA (limited-data brief theme) |
| A3 | Optional full FT on PhraseBank only |
| A4 | PubMedQA: LoRA target module sweep minimal (`q,v`) vs extended (attention + FFN) |

### 8.2 Five tracks (per dataset)

| Track | Trainable components | Selection on validation |
|-------|----------------------|-------------------------|
| **T0 Zero-shot** | None | N/A |
| **T1 LoRA** | Adapters on **query & value** (slides); rank r ∈ {4,8,16} | Best r by validation metric |
| **T2 QLoRA** | Same adapter config as **best LoRA r** | Fixed after T1 |
| **T3 Prefix-Tuning** | Decoder **past_key_values** prefix (K/V); tune `num_virtual_tokens` ∈ {8,16,32,64} | Best prefix length |
| **T4 SimplexLoRA** | Warm-up rank allocation; **total param budget matched** to best LoRA run | Budget match rule documented below |

**SimplexLoRA budget matching:** If best LoRA uses r=8 on Q/V across L adapter locations with total trainable count N, set SimplexLoRA initial r₀ and adapter set so **total trainable parameters ≈ N** (±5%), per Shalygin et al. and slides.

### 8.3 Order of execution

```mermaid
flowchart TD
  A[Prepare data and prompts] --> B[T0 Zero-shot all datasets]
  B --> C[T1 LoRA rank sweep]
  C --> D[T2 QLoRA at matched rank]
  C --> E[T4 SimplexLoRA same budget]
  B --> F[T3 Prefix length sweep]
  C --> G[Test evaluation all selected configs]
  D --> G
  E --> G
  F --> G
```

### 8.4 PubMedQA role in matrix

- Run **all five tracks** on PubMedQA for consistency (20 combinations).
- **Emphasize analysis** over raw score chasing: parameter efficiency, domain-shift narrative, optional full FT ablation.
- Consider **not** running SimplexLoRA on artificial 211k pretrain unless time allows — keep labeled split protocol clean.

### 8.5 Professor notebook mapping

| BERT notebook step | FLAN-T5 project equivalent |
|--------------------|----------------------------|
| `load_dataset` + subsample | Full or stratified splits per §7 |
| `AutoModelForSequenceClassification` | `AutoModelForSeq2SeqLM` |
| `LoraConfig` + `get_peft_model` | Same; `TaskType.SEQ_2_SEQ_LM` |
| `TrainingArguments` + `Trainer` | Same; `predict_with_generate=True` for eval |
| `compute_metrics` accuracy | Task metrics §10 |
| `results` dict + pandas | Central `results.json` / CSV |

Reference SST-2 accuracies (notebook): Head-Only 0.615, Full FT 0.90, LoRA 0.885 — use as **pedagogical baseline** only; do not expect same numbers on FLAN-T5 generative tasks.

---

## 9. Hyperparameters & Tuning Protocol

### 9.1 Shared training defaults (starting point)

| Hyperparameter | Value | Notes |
|----------------|-------|--------|
| Optimizer | AdamW (LoRA/Prefix); Adafactor optional for QLoRA memory | |
| Learning rate | 1e-4 – 5e-4 (LoRA); 1e-3 prefix (BERT notebook used 5e-4 LoRA, 1e-3 head) | Grid only if val unstable |
| Epochs | 3–5 (PhraseBank/Dolly/PubMedQA); 2–3 DialogSum | Early stop on val metric plateau |
| Batch size | 4 per device × grad_accum 4 → effective 16 | Tune to VRAM |
| Weight decay | 0.01 | |
| Warmup ratio | 0.06 | |
| LR scheduler | linear | |
| Max source length | 512 (768 for DialogSum if VRAM allows) | |
| Max target length | 32 (128 DialogSum summaries) | |
| Label smoothing | 0 | |
| Seed | 42 | |

### 9.2 LoRA / QLoRA

| Parameter | Value |
|-----------|--------|
| `r` | {4, 8, 16} |
| `lora_alpha` | 2×r (e.g. 16 when r=8) |
| `lora_dropout` | 0.05–0.1 |
| `target_modules` | Primary: `q`, `v` (T5 attention); PubMedQA ablation: add `k`, `o`, `wi_0`, `wi_1`, `wo` |
| `bias` | `none` |
| QLoRA | NF4, double quant, `bnb_4bit_compute_dtype=float16` |

### 9.3 Prefix-Tuning

| Parameter | Value |
|-----------|--------|
| `num_virtual_tokens` | {8, 16, 32, 64} |
| `prefix_projection` | false initially (fewer params); try true if underfitting |
| Encoder prefix | **Off** (slides: decoder K/V prefix) |

### 9.4 SimplexLoRA

| Parameter | Suggested (from paper + slides) |
|-----------|----------------------------------|
| Warm-up repetitions K | 5 |
| Warm-up steps T per repetition | 10–50 (scale with dataset size) |
| λ (simplex reg) | paper default / grid {0.1, 1.0} |
| Post-search | Reinitialize adapters; train standard LoRA with learned ranks |
| Time accounting | Include warm-up in **total training time** metric |

### 9.5 Selection protocol

1. Train all candidates on **validation** only for model selection.
2. **Select:** smallest hyperparameter (rank or prefix length) that reaches **≥ 98% of best validation score** (tie-break toward fewer parameters) — or strict best if report requires.
3. Run **single test evaluation** per (dataset, track) with chosen hyperparameters.
4. Report confidence: fix seed; optional second seed {123} on PhraseBank for stability footnote.

### 9.6 Decoding (evaluation)

| Setting | Value |
|---------|--------|
| `num_beams` | 4 |
| `max_new_tokens` | Same as max target length |
| Post-process | Lowercase strip; map to label set for classification tasks |
| Forbidden | Change beams between methods for same dataset |

---

## 10. Evaluation Metrics & Baselines

### 10.1 Per-task metrics

| Dataset | Primary | Secondary |
|---------|---------|-----------|
| Financial PhraseBank | Macro-F1 | Accuracy, confusion matrix |
| Dolly IE | Token F1 | Exact match |
| DialogSum | ROUGE-L | ROUGE-1, chrF optional |
| PubMedQA | Macro-F1 | Accuracy |

**Implementation notes:**

- **Token F1:** Normalize whitespace/punctuation; tokenize target and prediction (simple whitespace or NLTK).
- **ROUGE-L:** `rouge-score` or `evaluate` metric; same stemming settings across runs.

### 10.2 Efficiency metrics (all runs)

| Metric | Definition |
|--------|------------|
| Trainable parameters | `sum(p.numel() for p in model.parameters() if p.requires_grad)` |
| Trainable % | trainable / total |
| Peak GPU memory | `torch.cuda.max_memory_allocated()` reset per run |
| Training time | Wall-clock train() only; SimplexLoRA includes warm-up |
| Samples/sec | From Trainer logs |

### 10.3 Baselines

| Baseline | Purpose |
|----------|---------|
| T0 Zero-shot | Frozen FLAN-T5 with task prompts |
| (Optional) Full fine-tuning | Upper bound on PhraseBank; cite cost |
| Professor BERT results | Pedagogical comparison in written report only |

### 10.4 Evaluation methodology (brief alignment)

- **Consistent conditions:** Same splits, prompts, decoding, metrics code.
- **Validation for selection; test for reporting.**
- **Qualitative error analysis:** 10 failures per dataset per method (especially PubMedQA maybe/no confusion).
- **Report tables:** Method × Dataset × {metric, params, memory, time}.

---

## 11. Implementation Architecture

**No code in this section** — repository layout and module responsibilities only.

### 11.1 Proposed repository layout

```
DLEndSem/
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml                 # seed, paths, model id
│   ├── datasets/
│   │   ├── phrasebank.yaml
│   │   ├── dolly_ie.yaml
│   │   ├── dialogsum.yaml
│   │   └── pubmedqa.yaml
│   └── methods/
│       ├── lora.yaml
│       ├── qlora.yaml
│       ├── prefix.yaml
│       └── simplexlora.yaml
├── data/
│   └── processed/                # cached jsonl or HF arrow exports
├── src/
│   ├── data/
│   │   ├── loaders.py            # load_dataset wrappers
│   │   ├── prompts.py            # instruction templates §7
│   │   ├── formatters.py         # input/target builders
│   │   └── splits.py             # stratified split utilities
│   ├── models/
│   │   ├── backbone.py           # load flan-t5, quantization
│   │   └── peft_factory.py       # LoRA, Prefix, QLoRA, SimplexLoRA builders
│   ├── training/
│   │   ├── trainer_factory.py    # TrainingArguments, collator
│   │   ├── run_zero_shot.py
│   │   ├── run_lora.py
│   │   ├── run_qlora.py
│   │   ├── run_prefix.py
│   │   └── run_simplexlora.py
│   ├── evaluation/
│   │   ├── metrics.py            # F1, ROUGE, EM
│   │   ├── generate.py           # batched inference
│   │   └── efficiency.py         # param count, VRAM
│   └── utils/
│       ├── logging.py
│       ├── seed.py
│       └── io.py                 # save metrics JSON
├── scripts/
│   ├── run_matrix.sh             # orchestrate 15/20 experiments
│   └── aggregate_results.py
├── notebooks/
│   ├── BERT_Fine_tuning.ipynb    # professor reference (read-only)
│   └── analysis.ipynb            # plots
├── artifacts/
│   ├── adapters/                 # per-run PEFT checkpoints
│   ├── metrics/                  # one JSON per run
│   └── figures/
└── docs/
    ├── paper_notes/              # 3 paper writeups
    └── PLANNING_TECH_SPEC.md     # this document
```

### 11.2 Module contracts

| Module | Inputs | Outputs |
|--------|--------|---------|
| `loaders.py` | dataset name, config | HF DatasetDict |
| `formatters.py` | raw row | `input_text`, `target_text` |
| `peft_factory.py` | method name, hyperparams | wrapped model |
| `run_*.py` | dataset config, method config | metrics JSON, adapter path |
| `aggregate_results.py` | metrics/*.json | summary CSV, LaTeX table |

### 11.3 Orchestration

- CLI pattern: `python -m src.training.run_lora --dataset phrasebank --rank 8 --output artifacts/run_id`
- `run_matrix.sh` loops datasets × methods; skips QLoRA if `bitsandbytes` unavailable (document failure).
- Store **config snapshot** alongside each artifact (YAML dump).

### 11.4 Logging

- Structured JSON lines: step, loss, eval_metric, memory, elapsed.
- Hugging Face `report_to="none"` unless team enables WandB.

---

## 12. Team Individual Contributions

Use this template in the final report; align with brief (“each member at least one experiment”).

| Member | Research & theory | Implementation | Experiments owned | Evaluation / analysis |
|--------|-------------------|----------------|-------------------|------------------------|
| **Aman** | Hu LoRA paper analysis | LoRA runner, rank sweep harness | PhraseBank + Dolly LoRA | Param efficiency plots |
| **Jai** | Prefix-Tuning paper | Prefix runner, prompt templates | DialogSum Prefix + zero-shot | ROUGE error analysis |
| **Udit** | QLoRA paper | QLoRA / bitsandbytes integration | QLoRA all datasets | VRAM / time benchmarks |
| **Mihir** | SimplexLoRA paper | SimplexLoRA integration | PubMedQA all tracks + data % ablation | Domain-shift / LoRA-weak writeup |

**Shared:** Dataset preprocessing, test-set evaluation script, final comparison tables, slides.

---

## 13. Timeline & Milestones

Assume course schedule with **initial evaluation ~21 Nov 2026** (per slides); adjust dates to actual syllabus.

| Phase | Milestone | Outputs |
|-------|-----------|---------|
| W1 | Literature + spec freeze | 3 paper summaries draft; this spec approved |
| W2 | Data + zero-shot | Processed splits; T0 metrics all datasets |
| W3 | LoRA + Prefix | Rank/prefix sweeps; validation curves |
| W4 | QLoRA + SimplexLoRA | Memory logs; budget-matched SimplexLoRA |
| W5 | PubMedQA + ablations | Domain-shift analysis; limited-data runs |
| W6 | Test eval + report | Final tables, figures, individual sections |
| Initial eval (if prior) | Papers + datasets + theory + arch plan | Slides 1–21 content |

---

## 14. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| DialogSum OOM | Training fails | Truncate to 512; gradient checkpointing; smaller batch; fewer epochs |
| SimplexLoRA not in PEFT | Implementation delay | Port reference code; fall back to standard LoRA + document gap |
| QLoRA unstable on T5-small | NaN / poor quality | Use fp16 compute; lower LR; verify `prepare_model_for_kbit_training` |
| PubMedQA label noise (maybe) | Low F1 | Macro-F1; report per-class; qualitative review |
| SimplexLoRA gains negligible on 77M | Weak contribution | Frame as **negative result** validating slides’ open question |
| Dolly filter too small | High variance | Report exact N; bootstrap CI on F1 |
| HF dataset revision | Non-reproducible | Pin `datasets` revision / save snapshot |
| Test leakage on PubMedQA | Invalid scores | Hold out official test or fixed 15% split never used in selection |

---

## 15. Success Criteria

### 15.1 Minimum viable project

- [ ] All **15** core experiments (3 datasets × 5 tracks) completed with test metrics logged.
- [ ] Three paper analyses and theoretical comparison section complete.
- [ ] Unified results table: task score, trainable params, peak memory, training time.
- [ ] Reproducible repo with configs and at least one scripted training entrypoint per method.

### 15.2 Target excellence

- [ ] PubMedQA fourth dataset with **documented LoRA inefficiency** analysis supported by numbers.
- [ ] Rank and prefix length selection protocol followed; ablation on limited data.
- [ ] Clear answer to slides’ question: *Do SimplexLoRA results from 8B models transfer to FLAN-T5-small?*
- [ ] Comparison visualizations (accuracy vs trainable params) mirroring professor notebook.

### 15.3 Non-goals

- Beating SOTA on DialogSum or PubMedQA leaderboard.
- Production medical deployment.

---

## 16. Appendix

### 16.1 LoRA equations (Hu et al.)

$$
h = W_0 x + \frac{\alpha}{r} B A x, \quad A \in \mathbb{R}^{r \times k},\; B \in \mathbb{R}^{d \times r}
$$

$$
\Delta W = \frac{\alpha}{r} B A
$$

Trainable per adapted matrix: \(r(d + k)\) vs full \(dk\).

### 16.2 Prefix-Tuning (Li & Liang)

Prepended virtual tokens \(P\) to keys/values in autoregressive stack; only \(P\) trained; model weights frozen.

### 16.3 QLoRA forward (Dettmers et al.)

$$
h = \mathrm{dequant}(W_4) x + \frac{\alpha}{r} B A x
$$

### 16.4 Method comparison table (from team slides, extended)

| Aspect | Prefix-Tuning | LoRA | SimplexLoRA | QLoRA |
|--------|---------------|------|-------------|-------|
| Base weights during training | Frozen | Frozen | Frozen | Frozen, 4-bit NF4 |
| What is learned | Attention K/V prefix | Low-rank weight deltas | LoRA with learned per-adapter ranks | LoRA adapters |
| Capacity control | Prefix length | Rank r (uniform) | Rank budget via simplex | Rank r (as LoRA) |
| Inference | Extra prefix compute | Can merge ΔW into W | Same as LoRA | Dequant + adapter |
| Best when (hypothesis) | Low data, steers generation | General efficient FT | Tight rank budget | GPU memory bound |

### 16.5 Key references

- Jin, Q., et al. (2019). PubMedQA. EMNLP-IJCNLP.
- Hu, J., et al. (2021). LoRA. ICLR 2022.
- Li, X. L., & Liang, P. (2021). Prefix-Tuning. ACL.
- Dettmers, T., et al. (2023). QLoRA. NeurIPS.
- Shalygin, I., et al. (2026). SimplexLoRA. EMNLP Findings.
- Christophe, et al. (2024). Med42 — full FT vs LoRA on medical benchmarks. arXiv:2404.14779.
- Vocabulary / OOV in medical summarization (2025). ACL Findings.

### 16.6 Professor notebook reference metrics (SST-2, BERT-base, 1k train)

| Method | Val accuracy | Trainable % |
|--------|--------------|-------------|
| Head-Only | 0.615 | ~0.0014% |
| Full FT | 0.900 | 100% |
| LoRA (r=8) | 0.885 | ~0.27% |
| Adapters | 0.880 | ~1.89% |
| Soft Prompt | 0.590 | ~0.0084% |

---

*End of Planning Tech Spec.*