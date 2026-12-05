# Bent but Linear: The Geometry of Stakes in LLMs

This repository contains the code behind the manuscript *Bent but Linear: The Geometry of
Stakes in LLMs*, together with every value and
figure it reports. The code computes these values directly. One command reruns the whole
pipeline: it caches activations, fits the stakes readout, computes every value, and draws
every figure.

## Where each value and figure is

`artifacts/manuscript/` has one folder for each section or appendix of the manuscript that
reports computed results. Each value and figure is in the folder of the section where it
appears in the manuscript. Folder names follow the manuscript's numbering: `05_methodology`
is Section 5, and `E_guttman_full` is Appendix E. Section 2 (Related Work) and Appendix A
(Stakes Rubric) report no computed values, so they have no folder.

| Folder | Manuscript | Figures |
|---|---|---|
| `00_abstract` | Abstract | |
| `01_introduction` | 1 Introduction | `situated_context_thirst.pdf` (Fig. 2) |
| `03_problem_setup` | 3 Problem Setup | |
| `04_dataset` | 4 Dataset Construction | |
| `05_methodology` | 5 Methodology | `bcpc_geometry.pdf` (Fig. 3), `bcpc_refined_stakes_box.pdf` (Fig. 4) |
| `06_guttman_effect` | 6 Why a Linear Readout Suffices: The Guttman Effect | |
| `07_controlled_evaluation` | 7 Controlled Evaluation | `severity_ladders_savings.pdf` (Fig. 5), `length.pdf` (Fig. 6), `verb.pdf` (Fig. 7), `nonmonotonic.pdf` (Fig. 8), `role_swap.pdf` (Fig. 9), `context_results.pdf` (Fig. 10) |
| `08_external_datasets` | 8 External Datasets | `mup_stakes_rating_box.pdf` (Fig. 11) |
| `09_discussion` | 9 Discussion | |
| `10_conclusion` | 10 Conclusion and Future Work | |
| `B_templates` | B Prompt Registers and Templates | |
| `C_deflation` | C Template Deflation | |
| `D_uncertainty` | D Uncertainty Estimation Details | |
| `E_guttman_full` | E Complete Results of the Guttman Analysis | |
| `F_readout_comparison` | F Linear Readouts and the Arc Length | `arc_length_readout_histograms.pdf` (Fig. 12) |
| `G_controlled_full` | G Complete Results of the Controlled Evaluation | |
| `H_external_full` | H Complete Results on the External Datasets | |

Figure 1, the pipeline overview, is a diagram and is not produced by the code.

### Reading `values.json`

Each folder's `values.json` has the form `{section, file, label, models, values}`:
`section` is the section's title, and `file` and `label` give its LaTeX source file and
label. `values` holds every number the section cites in its text. Under `values.tables`
are the section's tables, keyed by their LaTeX label. Values from other papers are not
included.

Values are unrounded, so they match the manuscript after rounding. They nest as follows:

- **One value per model:** `{model name: value}`
- **A value with an interval:** `{value, lower, upper, se_fit, se_test}`. The interval is
  `value ± z(level) · sqrt(se_fit² + se_test²)`. `se_fit` comes from task-level bootstrap
  refits, and `se_test` from resampling the evaluation set (Appendix D).
- **A cross-model summary:** `{per_model, min, max, ...}`, the aggregate the text cites.

A value that could not be computed is `null`. A value cited in several sections is computed
once, so it is identical in every folder that contains it.

`artifacts/ordinal_sweep.csv` lists the regularization strengths tried when fitting each
model's ordinal readout. For each strength it gives the cross-validated loss, convergence,
which strength was chosen, and the calibration-ladder reversal counts.

## Reproducing the results

Python 3.12 or later is required.

```
pip install -r requirements.txt
plotly_get_chrome            # once: kaleido needs Chrome to export the figures
python reproduce.py
```

Settings are in `config.yaml`. `reproduce.py` runs four stages:

1. **Cache:** runs all four models on every prompt corpus and stores the activations at
   one decoder layer per model.
2. **Fit:** fits PCA, template deflation, the between-class geometry and the ordinal
   stakes readout, with task-level bootstrap refits.
3. **Evaluate:** writes every `values.json`.
4. **Figures:** draws every figure.

Requirements and runtime:

- **No intermediate outputs are included.** Activation caches and fitted models are left
  out to keep the repository small, so the first run must start from stage 1. That means
  downloading Mistral Small 3.2 24B, Gemma 4 31B, Qwen3.8 27B and Muse Glimmer 30B from
  Hugging Face and running them on GPU. Some of these repositories may require accepting
  the model's licence and logging in with an access token.
- **The batch settings fit one A100 80 GB.** The `cache:` settings in `config.yaml`
  (`max_batch_tokens: 32768`, `max_batch_size: 128`) are set so that each model, loaded in
  bfloat16, caches its activations on a single A100 80 GB GPU without running out of CUDA
  memory. On a GPU with less memory, lower `max_batch_tokens` first.
- **Model weights are deleted after use.** Each model's weights are removed once its
  caches are written (`cache.delete_weights`).
- **Interrupted runs resume.** Caches that are already written are checked and reused. A
  model whose caches are all written is not loaded, so its deleted weights are not
  downloaded again; only its config and tokenizer are fetched to check the caches.
- **`--skip-cache` reruns stages 2–4 without loading any model**, using the caches from an
  earlier run.
- **`--skip-bootstrap` runs faster but drops the intervals.** It skips the bootstrap refits
  and test resamples.
- **A run overwrites the included values and figures.** It writes to `output_dir`
  (default `artifacts/`). To compare a rerun with the included results, set `output_dir`
  to another folder. If no model can be fitted (for example, `--skip-cache` without
  caches), stages 3 and 4 are not run and the included results are left unchanged.
- **The Qwen kernels install themselves.** On Linux with CUDA, `reproduce.py` installs
  Qwen3.8's linear-attention kernels (`flash-linear-attention`, `causal-conv1d`). Elsewhere,
  Qwen3.8 runs on a slower PyTorch fallback. If the install fails (for example, building
  `causal-conv1d` needs the CUDA toolkit), the run stops before stage 1; rerun with
  `--skip-qwen-kernels` to skip the install and use the fallback.

## Layout

```
reproduce.py              entry point (stages 1-4)
config.yaml               all settings
requirements.txt
stakes_score/
    corpora/              training task set and the inference prompt corpora
    models.py             the four models: loading, kernels, weight cleanup
    activations.py, cache.py   stage 1
    fitting/, fit.py      stage 2: PCA, deflation, BCPC, ordinal readout, bootstrap
    evaluation/           stage 3: computes every value once; sections.py writes each values.json
    figures/              stage 4
artifacts/
    manuscript/           values and figures by section (see above)
    ordinal_sweep.csv
```
