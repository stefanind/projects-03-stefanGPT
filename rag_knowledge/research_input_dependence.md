# Research Input Dependence Project

## Summary
My `research-input-dependence` project measures persistent and input-varying activity inside pretrained transformer models. I study residual-stream states and the writes made by whole blocks, attention, and MLPs. I built an activation-collection and analysis pipeline around the input variation ratio, or IVR, to distinguish a persistent mean from variation across sampled inputs. My saved results include comparisons across 42 models. I treat this as descriptive interpretability research rather than proof of universal invariance or causal function.

## Key Facts
- Repository: https://github.com/stefanind/research-input-dependence
- Project name in the README: Residual input variation
- Project type: Independent transformer activation analysis / interpretability research
- Current experiment configuration and comparison tables: `residual_input_dependence_v003`
- Input sample: 10,000 WikiText-103 raw text windows, sample seed 44
- Model input length: 128 tokens; configured batch size: 16
- Main tools: PyTorch and TransformerLens activation hooks
- Recorded model families include GPT-2, GPT-Neo, OPT, Pythia, BLOOM, OLMo, Qwen, Phi, and TinyStories

## What I Measure with IVR
For a fixed layer, token position, residual dimension, and activation target, I measure the activation across input chunks. I compute population mean, population variance, and mean-square activation energy. Energy decomposes into squared mean plus variance. My input variation ratio is `variance / (energy + epsilon)`, clamped to the range 0 to 1 in the implementation.

A low IVR means more of the measured energy comes from a persistent mean; a high IVR means more comes from input-to-input variation. I use denominator N for population variance, with no N-1 sample correction. These measurements concern my sampled input distribution; low IVR does not establish that an activation is independent of every possible input.

## How I Classify Activation Cells
I keep continuous IVR and energy measurements primary and use four descriptive classes:
- Inactive: energy is at most 1% of the layer's median energy.
- Consistent active: above the inactive threshold and IVR below 0.1.
- Mixed active: above the inactive threshold and IVR from 0.1 up to, but excluding, 0.5.
- Input-varying active: above the inactive threshold and IVR at least 0.5.

My classification unit is a layer-position-dimension cell. I do not describe these classes as a causal circuit decomposition or treat a low-energy cell as proof of a permanently unused neuron.

## Activation Targets I Compare
I apply the same energy and IVR analysis to four targets:
- `resid_post`: the residual state after a transformer block.
- `resid_delta`: the net block write, computed as `resid_post - resid_pre`.
- `attn_out`: the attention write into the residual stream.
- `mlp_out`: the MLP write into the residual stream.

This separates the accumulated residual state from what a block or component adds. I do not assume that a persistent residual state implies an equally persistent attention or MLP write.

## My Implementation Work
- I implemented activation collection with TransformerLens hooks and batch-wise processing.
- I built running statistics for mean, population variance, and mean-square activation without retaining every input's activations.
- I implemented IVR calculation, energy-aware classification, and layer and dimension summaries.
- I built reusable sampling, tokenization, collection, metric computation, plotting, and cross-model comparison stages.
- I added convergence snapshots, split-half reliability analysis, artifact checks, and unit tests for core calculations and collection behavior.

## Sampling and Cross-Model Comparability
I use seeded reservoir sampling over 4,096-character windows from the WikiText-103 raw training split, with dataset revision `b08601e`. I cache the selected raw windows and give each model the same sampled text windows. Each model uses its own tokenizer; I retain the first 128 tokens from windows long enough to supply them, without padding.

My comparison plots use relative layer depth. Because tokenizers, widths, and architectures differ, I interpret comparisons at the distribution level. I do not claim that token positions cover identical text spans or that individual residual dimensions are aligned across models.

## Recorded Results and an Example
My committed v003 comparison tables contain 42 models and 830 model-layer rows for each of the four activation targets. This is evidence of a completed analysis across those recorded configurations, rather than only a proposed model list.

For Qwen2.5-0.5B's final recorded layer, layer 23, the mean IVRs are approximately 0.918 for `resid_post`, 0.724 for `resid_delta`, 0.635 for `attn_out`, and 0.749 for `mlp_out`. These means summarize positions and dimensions within that layer. They illustrate different profiles for the accumulated state and component writes in this experiment; they are not a universal ordering across all models or layers.

## Convergence and Reliability Checks
I included optional convergence snapshots and seeded split-half statistics to examine sensitivity to sample size and input subsets. In the earlier v001 GPT-2 Small `resid_post` records, the 5,000-chunk IVR estimates correlate about 0.99968 with the 10,000-chunk reference, and overall split-half IVR correlation is about 0.99866.

Those are specific historical checks, not reliability estimates for every v003 model and target. The current v003 configuration disables snapshots and split-half collection by default. I do not report the 10,000-chunk reference's correlation with itself as independent validation.

## Pipeline and Reproducibility
My pipeline runs collection, metric computation, per-model analysis, and cross-model comparison, while keeping individual stages runnable. I save aggregate statistics, metric tensors, CSV tables, figures, and an experiment manifest. Writes use temporary files followed by replacement, completed stages can be skipped, and partial stages stop with an error instead of silently continuing.

The manifest records experiment and model configurations, model revisions where configured, dataset revision, package and CUDA versions, schema versions, Git commit, and whether the worktree was dirty. I support sequential model processing and optional cache clearing for constrained RunPod storage. I include unit tests, but these source records do not constitute a fresh test run for this knowledge entry.

## Relationship to My Other Research
My input-dependence project measures activation behavior in pretrained models. My separate `research-optimization-priors` project tests whether data-derived or teacher-derived signals improve small language-model training. I keep the measurement results here distinct from training interventions and optimization claims in that other project.

## Technologies
Python, PyTorch, TransformerLens, Hugging Face Transformers and datasets, WikiText-103, Matplotlib, YAML configuration, CUDA, RunPod, and Python unittest.

## Answer Boundaries
I describe this work as independent empirical activation analysis. I do not claim a publication, universal input invariance, a complete explanation of model reasoning, causal feature importance, pruning safety, training improvements, or performance gains from these measurements alone. I distinguish committed results from fresh runs and keep conclusions tied to the sampled distribution, activation basis, target, model, and classification thresholds.

## Source Snapshot
Reviewed on November 2, 2026, against [the repository snapshot](https://github.com/stefanind/research-input-dependence/tree/655cec457963635b75fcb0d91e4e36f4b42b20fa), commit `655cec457963635b75fcb0d91e4e36f4b42b20fa`. Primary evidence includes `README.md`, `configs/`, activation collection, running-statistics and IVR code, experiment orchestration, `tests/test_core.py`, the v003 manifest and comparison CSVs, and the v001 GPT-2 Small convergence and reliability CSVs. Numerical examples above are read from committed tables, not newly executed experiments.
