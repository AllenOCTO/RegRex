---
title: Infrastructure
---

<div class="regrex-hero regrex-hero--section" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# Infrastructure

<p class="regrex-tagline">Same command.<br>Laptop, cluster or capsule.</p>

The `regrex` package runs anywhere with Python; a CUDA GPU is optional. The
repository also ships Dockerfiles and Beaker tooling for the platforms we run
on most, and these pages set them up.

[Portable Docker image](docker.md){ .md-button .md-button--primary }
[Beaker setup (Allen Institute internal)](beaker.md){ .md-button }

</div>

![Professor Rex holds both palms open, giving two results equal attention](../assets/rex-compare-matched.png){ .regrex-mascot width="1254" height="1254" }

</div>

## Design principle

RegRex runs anywhere with Python 3.12+. A CUDA GPU is optional for inference and the CPU tutorials and recommended for training; the lockfile resolves CPU PyTorch wheels for macOS, including Apple silicon, but RegRex is not tested on macOS. The same `uv run python regrex/train.py ...` command works on a laptop, a lab server, or a cloud cluster. Infrastructure-specific configuration (Docker images, job specs, storage mounts) is kept separate from the core codebase.

For a portable starting point we ship a general-purpose GPU Docker image that runs anywhere. We also provide detailed setup instructions for the OCTO Beaker infrastructure (Allen Institute internal; including prebuilt Beaker images) and CodeOcean (including how to configure capsules and data assets). The same principles apply to any other compute environment.

<div class="grid cards" markdown>

- :material-docker:{ .lg .middle } __Docker (portable GPU image)__

    ---

    Build the root `Dockerfile` and run RegRex anywhere Docker and an NVIDIA runtime are available — no platform lock-in, no credentials.

    [:octicons-arrow-right-24: Docker setup](docker.md)

- :material-server:{ .lg .middle } __OCTO Infrastructure (Beaker, Allen Institute internal)__

    ---

    Run experiments on OCTO infrastructure with prebuilt Docker images and programmatic Beaker submission.

    [:octicons-arrow-right-24: Beaker setup](beaker.md)

- :material-flask:{ .lg .middle } __CodeOcean__

    ---

    Reproducible compute capsules for scientific workflows with managed data assets.

    [:octicons-arrow-right-24: CodeOcean setup](code-ocean.md)

</div>
