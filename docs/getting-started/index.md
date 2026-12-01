---
title: Getting Started
---

<div class="regrex-hero regrex-hero--section" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# Getting Started

<p class="regrex-tagline">Install it once.<br>Predict the same day.</p>

Everything needed to get RegRex running: prerequisites, the `uv` install,
optional experiment tracking, and a first prediction from real DNA. Nothing on
these two pages trains a model.

[Install RegRex](installation.md){ .md-button .md-button--primary }
[Quick start](quick-start.md){ .md-button }

</div>

![Professor Rex carefully adjusts a knob on a small model instrument](../assets/rex-tune-matched.png){ .regrex-mascot width="1254" height="1254" }

</div>

## The two pages

<div class="feature-grid" markdown="1">

<div class="feature-card" markdown="1">

### Set up

Prerequisites, installing `uv` and the package, and the dependency groups that
decide which extras you pull in.

Then [experiment tracking with W&B](installation.md#experiment-tracking-with-wb)
— recommended before you train, and explicitly optional if you would rather opt
out — followed by
[verifying the install](installation.md#verify-installation) and
[troubleshooting](installation.md#troubleshooting).

[Installation](installation.md)

</div>

<div class="feature-card" markdown="1">

### First results

List the registered models, then take a real HBE1 sequence from DNA to a plot
with pretrained Enformer. Runs on a CUDA GPU or a CPU (about 6 GB RAM and 2 minutes
on 4 cores, after a one-time weight download); no training run and no W&B login.

Then the [configuration system](quick-start.md#configuration-system), the
[available models](quick-start.md#available-models), and
[first runs by task](quick-start.md#first-runs-by-task).

[Quick start](quick-start.md)

</div>

</div>

## After that

- [Tutorials](../tutorials/index.md) — runnable workflows on real and synthetic data
- [Guides](../guides/index.md) — how each entry point works and how to configure it
- [API reference](../api/index.md) — every public symbol, with its docstring
