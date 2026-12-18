# Independent research protocol

## Evidence-derived hypothesis

Public material available on 2026-12-18 supports the following clues, not a
complete algorithm:

- roughly 18M parameters;
- no agent, pretraining, frozen encoder, or trajectory optimization;
- more than ten simulated expert trajectories from RoboTwin `handover_block`;
- a visual/fisheye demonstration without language;
- claimed zero-shot transfer to a physical setup and tests across embodiments;
- separate reports of an interpretable JEPA space, LLM/agent integration, and
  continuous spoken modifiers such as “slower” and “steady”.

We therefore study this falsifiable hypothesis:

> A small end-to-end visual JEPA, trained with an intent-to-action quotient and
> an encoder-side demand/supply constraint, can learn bimanual handover from
> 10–16 expert trajectories and generalize to spatially held-out object poses.

This is an independent hypothesis inspired by public descriptions. It is not
the unreleased author's method.

## Model

The default model is trained from scratch and contains no frozen component:

1. one shared ResNet-18-sized visual encoder for head and wrist views;
2. an attention-weighted multi-view representation plus robot joint state;
3. a 192-dimensional projected JEPA endpoint;
4. a latent dynamics predictor conditioned on a 16-step action chunk;
5. one shared action operator called with either observed local displacement
   or detached future-goal displacement;
6. endpoint variance/covariance regularization and an experimental one-sided
   demand/supply bridge acting upstream.

The bridge follows the public relation `demand = sqrt(regularity * endpoint
excitation)`, `supply = min(encoder excitation, h->z transmission)`, and
penalizes only `log(demand) > log(supply)`. It is deliberately labeled an
experimental estimator; exact SADL reproduction continues to use official
code.

## Split and leakage controls

- Index all 50 public expert episodes before fitting anything.
- Estimate the initial red-block image centroid from frame zero.
- Select the central 10/12/16 episodes for training and reserve spatial
  extremes for held-out evaluation.
- Fix the split tie-break seed at 47 for every optimization seed, so seed
  comparisons do not silently change the demonstrations.
- Fit state/action normalization on training episodes only.
- Define one deployable visual goal before training: the terminal observation
  of the training episode whose initial block position is the training-set
  medoid. The same fixed reference is used for every training and evaluation
  window; it never comes from a held-out episode.
- Use the state actually reached after the 16-step action chunk as the JEPA
  successor. Never use an evaluation rollout's future observation as an input.
- Never choose a checkpoint or hyperparameter using held-out closed-loop
  success. Use training loss and a fixed epoch budget.
- Report every registered seed, including failures.

## Experiment matrix

Primary runs use 12 trajectories and seeds 47/48/49:

| Variant | Purpose |
|---|---|
| `full` | proposed independent construction |
| `no_sadl` | remove upstream supply constraint |
| `no_jepa` | remove future latent prediction |
| `goal_bc` | goal-conditioned behavior-cloning control |
| `no_intent` | current-state behavior cloning without displacement |

Then run the full method with 10 and 16 trajectories to expose data scaling.

## Decision metrics

The primary result is closed-loop simulator success on held-out positions.
Offline action MAE, future-latent cosine, excitation capacity, and fisheye
stress tests are diagnostics only. None may be substituted for robot success.

The downloaded HDF5 files do not contain the original simulator seeds or object
poses, so their exact resets cannot be replayed. Closed-loop spatial OOD is
therefore preregistered as 16 deterministic positions on the inset boundary of
the public task reset box: the perimeter of the 5x5 grid formed by
`x = linspace(-0.245, -0.055, 5)` and `y = linspace(0.005, 0.245, 5)`. The
target is fixed at `(0.2438, 0.1625)`. That coordinate is back-projected from
the blue target centroid in the fixed goal episode's initial head-camera frame,
using its stored calibration and the public target plane at `z=0.746 m`. It was
fixed before any closed-loop policy result was observed. This grid is stronger
and more reproducible than retrospectively choosing favorable random seeds.

The first study does not claim physical zero-shot transfer, cross-embodiment
transfer, full interpretability, or that JEPA is “solved”. Those require
separate preregistered experiments after the simulator result survives the
ablations.
