# Migration guide

## Variant effect prediction

For a multi-track model, set `variant_effects.target_idx` explicitly when running
the variant effects CLI. Earlier versions selected all tracks when this option
was omitted. Pass a track name, index, or list of the tracks you want to score.
A single-track model still selects its only track automatically.
