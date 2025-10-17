## TODOs and thoughts on next steps

High-priority next steps:

- [ ] Add single sequences (non-orthologous) to training set to increase diversity, currently only orthologous windows are used
- [ ] Add handling for overlapping windows in train/test splits
- [ ] Verify if putting the orthologous sequences in each batch during training helps model performance

Higher effort, longer-term improvements:

- [ ] Support scaling to more species -- would require handling more complex orthology graphs, splits; explore the idea to map bigger regions and create test-train splits based on those regions while aligning smaller windows within them?

Loose points:

- [ ] Is zarr best choice? This data seems to not be very big, so maybe simpler formats (e.g. hdf5) would be easier to work with?
- [ ] The scripts directory is getting out of hand, should move it to a separate repo?