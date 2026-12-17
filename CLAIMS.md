# Claims ledger

This ledger separates public evidence from interpretation. Update it when the
announced post-SADL work is actually released.

| Claim | Status on 2026-12-18 | What this repository can test |
|---|---|---|
| Junhan Sun publicly said he had “completely solved JEPA” | Public social-media claim | Record the claim only; no technical conclusion |
| The newly announced method solves JEPA in general | Not testable: no official paper, code, weights, or complete protocol was public when this repository was created | Nothing yet; an adapter is intentionally deferred |
| SADL reduces representation collapse | Paper, official code, and released artifacts exist | Re-run official training cells and compare explicitly declared ablations when those protocols are available |
| INTACT enables search-free control | Paper, official code, weights, and evaluation protocol exist | Evaluate released or newly trained checkpoints with the Direct planner and confirm that no candidate search was used |
| A released checkpoint reaches the paper's reported success rate | Testable, but this is checkpoint verification rather than training reproduction | Run three seeds × 100 episodes using the pinned evaluator and dataset |
| A fresh training run reaches the reported result | Testable with four GPUs and the original dataset | Run a pinned one-epoch cell, then evaluate the exported checkpoint |

## Evidence policy

- “Verified checkpoint” means evaluation of an author-provided weight file.
- “Reproduced training” means starting from initialization under the recorded
  training protocol and evaluating the resulting weight file.
- A smoke run with fewer than 100 episodes per seed is labeled `smoke`, never
  presented as a paper-level reproduction.
- Third-party repositories such as `open_solved_jepa` and `Roll-JEPA` are
  independent projects. Their results are not evidence for the unreleased
  method.

