# Results snapshot: 2026-12-18

This snapshot contains the current results of the independent RoboTwin
Intent-JEPA study. It reports completed measurements without assigning them to
the unreleased post-SADL method.

## Completed evidence

- 21/21 registered training runs completed for 100 epochs.
- No run contained a non-finite recorded metric or a non-zero process return
  code.
- The primary 12-demo matrix covers five variants and seeds 47/48/49.
- Full-method data scaling covers 10/12/16 demonstrations and the same three
  seeds.
- Six held-out offline milestones were evaluated for `full_n12_s47`.

Closed-loop RoboTwin success has **not** been measured yet. Every published
offline JSON therefore retains `closed_loop_success: null`.

## Final training diagnostics, 12 demonstrations

Values are mean ± sample standard deviation over three seeds. These are
training diagnostics, not robot success rates. Total losses are not compared
across variants because their optimized objectives differ.

| Variant | Goal action loss ↓ | Hidden centered energy | Latent centered energy |
|---|---:|---:|---:|
| `full` | 0.00447 ± 0.00095 | 0.85057 ± 0.00348 | 0.89365 ± 0.02070 |
| `no_sadl` | 0.00139 ± 0.00022 | 0.75563 ± 0.04435 | 0.91449 ± 0.03553 |
| `no_jepa` | 0.00039 ± 0.00005 | 0.82742 ± 0.00859 | 0.67628 ± 0.00759 |
| `goal_bc` | 0.00277 ± 0.00139 | 0.19261 ± 0.10432 | 0.04459 ± 0.05840 |
| `no_intent` | 0.00040 ± 0.00009 | 0.29850 ± 0.01125 | 0.90808 ± 0.00215 |

The curves contain transient energy decreases. For example,
`full_n12_s47` reaches its minimum recorded training hidden/latent centered
energy at epoch 11 (0.345/0.261), then ends at 0.855/0.917. The complete
curves are included so these non-monotonic periods are not hidden by final
values.

## Full-method data scaling

Final diagnostics, mean ± sample standard deviation over three seeds:

| Demonstrations | Goal action loss ↓ | World loss ↓ | Hidden energy | Latent energy |
|---:|---:|---:|---:|---:|
| 10 | 0.00502 ± 0.00243 | 0.02635 ± 0.01318 | 0.83941 ± 0.02310 | 0.87885 ± 0.03972 |
| 12 | 0.00447 ± 0.00095 | 0.01504 ± 0.00349 | 0.85057 ± 0.00348 | 0.89365 ± 0.02070 |
| 16 | 0.00435 ± 0.00082 | 0.01485 ± 0.00332 | 0.85233 ± 0.00578 | 0.89998 ± 0.02359 |

All three data sizes use goal episode 8. Optimization seeds share the same
split and normalization within each data size.

## Held-out milestones: `full_n12_s47`

All 2,531 windows come from the 38 spatially held-out episodes.

| Epoch | Normalized action MAE ↓ | World cosine ↑ | Latent centered energy | Hidden centered energy |
|---:|---:|---:|---:|---:|
| 1 | 0.27715 | 0.86018 | 0.63261 | 0.64317 |
| 5 | 0.19120 | 0.93036 | 0.85423 | 0.81043 |
| 10 | 0.20571 | 0.81907 | 0.69923 | 0.71333 |
| 25 | 0.14797 | 0.93299 | 0.96135 | 0.86839 |
| 50 | 0.23559 | 0.97147 | 0.06420 | 0.27674 |
| 100 | 0.12284 | 0.96899 | 0.93392 | 0.87569 |

Epoch 50 illustrates why cosine alone is not used as a representation-health
criterion in this repository: it has the highest listed world cosine while its
centered-energy diagnostics are the lowest.

## Files

- `training_runs.csv`: one row per run, including final and minimum metrics.
- `training_groups.csv`: three-seed group statistics.
- `curves/*.jsonl`: all 100 epoch rows for every run.
- `run_manifest.json`: sanitized training contracts without machine-local
  input/output paths.
- `offline_milestones.csv`: compact milestone table.
- `offline_milestones/*.json`: evaluator outputs with explicit evidence labels.
- `matrix_summary.json`: registered-run and failure count.

## Interpretation boundary

Offline action error, cosine, excitation, and centered energy are diagnostics.
They do not establish closed-loop task completion. The primary endpoint remains
success on the preregistered 16-position RoboTwin evaluation, followed by the
registered ablations and seeds.
