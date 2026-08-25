# Experiment cohort manifests

Keep small, version-controlled cohort definitions here. Large images, point
sets, HDF5 files, and archives remain under `.local/data/`.

Required fields for a sample-level CSV manifest are:

```text
dataset_id,experiment,identity,sample_path,split
```

Optional fields such as `family`, `stage`, `fold`, and `notes` may be added.
`sample_path` is relative to the registered dataset path in
`configs/datasets.toml`.
