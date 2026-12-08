# smallestAI-Vision Autoresearch Directives

Goal: Minimize `val_bpb` (validation bits-per-byte) on multimodal OCR/UI/VQA distillation
within a strict wall-clock budget per experiment (`--budget-seconds 300`), while keeping
physical parameters <= 64M and average MoR loops <= 2.2.

## Levers You May Tune in `autoresearch/run_experiment.py`
1. `prelude_layers` / `loop_layers` / `coda_layers` / `max_loops`
2. `full_attn_every` (ratio of GatedDeltaNet-2 vs GatedFullAttention)
3. `muon_lr`, `adamw_lr`, `kl_temperature`, `cka_weight`
4. `mor_target_pass_ratio` (compute allocation between fast background vs deep text/UI patches)

## Acceptance Rule
Keep an edit only if `val_bpb` improves without exceeding `64M` parameters.
