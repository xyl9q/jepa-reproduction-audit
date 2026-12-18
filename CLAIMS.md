# Evidence and attribution ledger

This file defines what the repository's labels mean. It is an attribution and
evidence boundary, not an assessment of statements made by other researchers.

| Repository statement | Evidence status |
|---|---|
| The intent operator follows INTACT's shared local/goal input grammar and asymmetric gradient contract | Derived from the public INTACT method and code |
| The bridge follows the public demand/supply relationship associated with SADL | Relationship is public; the compact capacity estimator in this repository is an independent implementation |
| The default model has 18,205,473 parameters and is trained without pretraining or frozen components | Directly measured from this implementation |
| 21 registered training runs completed | Supported by the published contracts, complete 100-epoch curves, and zero-failure matrix summary |
| A metric is a held-out offline diagnostic | It was evaluated on the registered held-out HDF5 episodes; it is not a simulator success rate |
| A result is closed-loop evidence | Reserved for a completed RoboTwin rollout evaluated by the task's success predicate |
| This repository exactly reconstructs an unreleased method | Not claimed |

## Result labels

- **Training diagnostic:** a metric computed on minibatches from registered
  training demonstrations.
- **Offline held-out diagnostic:** a metric computed without simulator
  interaction on registered held-out demonstration windows.
- **Closed-loop result:** success/failure from simulator interaction under a
  fixed reset and success predicate.
- **Smoke:** an environment or pipeline check that is excluded from research
  conclusions.
- **Independent implementation:** a method built from public principles and
  clearly identified design choices, not assumed to be source-identical to an
  unavailable implementation.

## Publication policy

- Publish every registered seed, including failures.
- Keep raw curves alongside aggregate tables.
- Do not substitute offline action error or cosine for closed-loop success.
- Do not label the experimental demand/supply estimator as official SADL.
- Add new evidence as dated snapshots rather than silently replacing earlier
  results.
