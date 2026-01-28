# Beaker Experiments

This directory contains Beaker experiment configurations for running training and generation workflows on cluster computing infrastructure.

## What is Beaker?

[Beaker](https://beaker.org/) is a collaborative platform for running reproducible machine learning experiments on cloud infrastructure.

## Running Experiments

Note: currently this directory contains banch of yaml files that are hard to track. It should be cleaned up in the future & moved to use `beaker-py`.

### Submit an Experiment

To test the codebase after significant changes run the following command to test training (in the future, we should expand this to generation, inference, evals etc. as well):

```bash
# Submit experiment
beaker experiment create beaker/experiments/tests/single_real_fast.yaml
```
