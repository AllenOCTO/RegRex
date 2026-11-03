# RegRex user profiles

Use these profiles for the workflows affected by a change. They describe overlapping
needs, not rigid job titles. Report concrete conflicts without requiring every profile
to use every feature. Respect the current API contract and its documented exceptions.

## Biologist: notebook-based analysis

- **Who:** uses tools such as Scanpy or scvi-tools to answer biological questions and
  wants a similarly approachable experience for regulatory genomics. Comfortable
  adapting Python notebooks and working with annotated data; not necessarily familiar
  with PyTorch, Hydra, or model development. May return after weeks away.
- **Workflow:** apply a pretrained model, compare cell types or conditions, interpret
  predictions or variant effects, and make clear biological figures.
- **Needs:** a short path from question to result; discoverable operations and readable
  summaries; runnable examples with visible outputs; errors that explain the next step.
- **Red flags:** training infrastructure required before pretrained inference; Hydra
  syntax required for a first result; unexplained model terminology; outputs that need
  substantial extra work to interpret; two words for the same idea.

## Applied ML biologist: interactive experimenter

- **Who:** compares models, datasets, and training setups in notebooks. Runs
  cross-validation and finetuning, then moves promising experiments to the cluster.
  Knows PyTorch and some Hydra.
- **Needs:**
  - Python overrides, a cheap preview, and the resolved config with value origins;
  - independent experiments in one session;
  - replacing a model, loss, or data component without forking the code;
  - results that chain into another experiment;
  - lossless notebook-to-YAML-to-CLI execution for exportable recipes.
- **Red flags:** hidden state or unexpected mutation; silently non-exportable objects;
  different Python/CLI behavior for the same recipe. Explicitly borrowed
  `Model.from_module()` modules may train in place; live components may run only in
  Python if export errors clearly name the component and next action.

## ML researcher: method development and experiments at scale

- **Who:** prototypes architectures, losses, and evaluation methods in notebooks or
  scripts, then runs reproducible benchmarks and headless sweeps. Reads and extends
  the source; uses external configs and installed packages on shared compute.
- **Needs:**
  - replaceable components through existing interfaces, including differentiable
    one-hot inputs for sequence optimization;
  - explicit shapes, target semantics, splits, seeds, and comparable metrics;
  - Python/CLI parity for exportable recipes, isolated runs, and reliable resume;
  - checkpoints with config and provenance, portable results, and early failures;
  - explicit breaking-change notices and no dependence on a source checkout.
- **Red flags:** hardwired models or losses; train/test leakage; broken gradients;
  silent config shadowing; incompatible runs resuming each other; irreproducible comparisons.

## Workflows that cross profiles

| Workflow | Review question |
|---|---|
| Pretrained prediction and interpretation | Can a returning biologist get a labeled, interpretable result without learning the training stack? |
| Finetuning and benchmarking | Can users compare held-out results, inspect configuration, and move an exportable recipe to the cluster? |
| Enhancer design and MPRA | Can users express target/off-target activity, inspect constraints and candidates, and retain sequence identity and provenance for downstream evaluation? |
| Custom methods | Can a researcher replace a component and test it on small data before scaling, with ownership and export limits made explicit? |

Review current workflows through existing entrypoints. Future experiment classes
remain design proposals until implemented.
