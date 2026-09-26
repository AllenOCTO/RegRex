# RegRex user profiles

Use these profiles when reviewing changes to the public Python API, the CLI, or
configuration. Trace each profile's typical workflow through the change instead of
reading the diff in the abstract. When the profiles pull in different directions,
report the conflict. For example: a convenience for the genomics researcher that hides
control from the ML researcher.

## Genomics researcher: occasional notebook user

- **Who:** a computational biologist who returns to RegRex every few weeks. Mostly
  evaluates and applies pretrained models (predictions, interpretation, variant
  effects), and occasionally trains or finetunes on their own data. Fluent in Python,
  pandas and notebooks; does not know Hydra; forgets the API between visits.
- **Needs:**
  - a first result with few concepts to learn, and sensible defaults;
  - `preview()` before anything expensive;
  - errors that say what to do next;
  - documentation examples that run;
  - results as pandas or xarray objects.
- **Red flags:**
  - any step that requires Hydra syntax;
  - silent wrong answers, such as metrics computed on training data or a mistyped
    setting that is ignored;
  - internal jargon in errors or `help()`;
  - two words for the same idea.

## Applied ML biologist: interactive experimenter

- **Who:** a computational biologist who compares models, datasets and training setups
  in notebooks. Runs early experiments, cross-validation and finetuning, then moves
  promising runs to the cluster. Knows PyTorch well and Hydra somewhat.
- **Needs:**
  - overrides from Python;
  - several experiments in one session without state leaking between them;
  - the resolved config, and where each value came from;
  - replacing one component (a custom `BaseModel`, in-memory data, a loss) without
    forking the code;
  - results that chain into the next experiment;
  - notebook to YAML to cluster with nothing lost.
- **Red flags:**
  - hidden global state;
  - objects mutated by `run()`;
  - live objects that silently break export;
  - features available only in Python, or only on the CLI.

## ML researcher: headless at scale

- **Who:** runs many jobs headlessly with Hydra and `regrex-train` from an installed
  package on the cluster: sweeps, preemptible restarts, external config directories,
  W&B. Reads the source; writes custom models, losses and configs.
- **Needs:**
  - parity between the Python API and the CLI, and stable config keys;
  - deterministic run directories and automatic resume;
  - checkpoints that carry their config and provenance;
  - failures before GPU time is spent;
  - no dependence on a source checkout;
  - explicit notice of breaking changes.
- **Red flags:**
  - behavior that differs between a source checkout and an installed wheel;
  - results that cannot cross process boundaries;
  - silent config shadowing;
  - breaking changes without release notes.
