# LEDIDI Implementation TODO

- [x] Pretrained Enformer loading from HuggingFace and local checkpoints
- [x] Core Ledidi optimization framework in `enhancerdesigner/generating/generator.py`
- [x] Sequence providers: `RandomSequenceProvider`, `FileSequenceProvider`, `PreDefinedSequenceProvider`
- [x] Main generation entry point with Hydra config support (refactored `generate.py`)
- [x] Basic one-hot encoding utilities in data module

## 🔧 HIGH PRIORITY FIXES

- [x] Fix config paths in `conf/config_generate.yaml` (generating/ → generator/)
- [x] Handle padding of input seuqnces smaller than model input -- handle centering properly; add padding logic & sequence length settings
- [x] Figure out the output of the model and expected model output in ledidi
- [ ] Implement missing `GenomicRegionProvider` class
- [ ] Standardize nucleotide encoding between `data/zarr_build.py` and `generating/inputs.py`
- [ ] Fix logging ledidi history to WandB

## 🧪 TESTING INFRASTRUCTURE  

- [x] Create `tests/generating/` directory
- [x] Unit tests for all SequenceProvider classes
- [x] Integration tests for `generate.py` workflow
- [x] End-to-end generation pipeline tests
- [x] Encoding consistency validation tests
- [ ] Test ledidi on the ledidi examples

## 📁 REFACTORING & CLEANUP

- [ ] Move `generating/inputs.py` → `data/inputs.py`
- [ ] Merge one-hot conversion functions into `utils/`
- [ ] Remove duplicate encoding implementations
- [ ] Add input validation for model compatibility
- [ ] Log the seuqnece in letters rather than one-hot for easier interpretability
- [ ] Add dome plots and visualizations of the sequence changes
