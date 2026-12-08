# Archived training configs

Superseded `config_lambda_*.yaml` training configs, kept for reference/
reproducibility but not used by any current training workflow. The
active config is `../config_lambda_symgrid_doubled_eta_mirror_augment.yaml`
(current production checkpoint -- see
`js-contrib/contribs/FnoHydro/CURRENT_MODEL_STATUS.md`).

| Config | What it was |
|---|---|
| `config_lambda_symgrid_eta4_n65_notemp_extended_90split_etamodes32.yaml` | Immediate predecessor of the "doubled" lineage (same architecture/recipe, half the training data). Direct parent referenced throughout the investigation docs for before/after comparisons. |
| `config_lambda_symgrid_doubled_warmrestarts.yaml` | Warm-restart LR-schedule ablation on top of "doubled" -- tested, not an improvement, not adopted (`CURRENT_MODEL_STATUS.md` section 5). |
| `config_lambda_symgrid_2030only_doubled200.yaml` | Single-centrality (20-30% only) variant of "doubled", used for an early overfitting/train-vs-validation check. |
| `config_lambda_widened_eta4_n65.yaml`, `config_lambda_widened_eta4_n65_notemp_extended_90split.yaml`, `config_lambda_widened_eta4_n65_notemp_extended_90split_etamodes32.yaml` | Earlier "widened eta range and cell count" lineage, superseded once the symmetric-grid (`symgrid`) pipeline replaced the `2N+1`-point grid (see `PARTICLIZATION_INVESTIGATION.md`). |
| `config_lambda_32step_tau120.yaml`, `config_lambda_32step_tau120_maskedloss.yaml` | Earliest Lambda Cloud configs, original `eta2_n33` grid, predate the symmetric-grid/widened-eta work entirely. |
