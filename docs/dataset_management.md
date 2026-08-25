# Dataset management

All local datasets for this project live under one untracked root:
`.local/data/`. Code, configuration, and documentation must not introduce a
second dataset root.

The tracked registry [`configs/datasets.toml`](../configs/datasets.toml)
describes every top-level collection and its role:

- `raw` — original observations that must not be edited in place;
- `source_archive` — immutable compressed source packages;
- `derived` — detector inputs, point sets, and HDF5 training data;
- `experiment` — fixed cohorts used by a named paper experiment;
- `distribution` — compact datasets prepared for sharing;
- `metadata` — manifests describing a distribution or experimental cohort.

## Build and inspect the index

From the repository root:

```powershell
python -m tools.data.index_datasets build
python -m tools.data.index_datasets list
```

The build command atomically replaces `.local/data/dataset_index.json`. The
index contains one summary per registered dataset: location, role, file count,
size, format distribution, and a stable aggregate path/size fingerprint. It
does not contain a row for every file.

Rebuild the index after adding, removing, renaming, or regenerating data. A
registered path that is missing makes the command return a non-zero status.

## Experimental cohorts

A paper cohort is not defined by manually copying folders. Store a CSV or JSON
manifest under `datasets/manifests/` containing the dataset id, identity,
sample path, split, and experiment name. Commit the manifest, while keeping the
large files under `.local/data/`. This preserves the exact membership of
longitudinal, family, and unrelated-individual experiments.

Before starting an experiment:

1. rebuild the dataset index;
2. resolve every manifest entry against the index;
3. write the registry fingerprint and manifest path into the experiment
   output.

Raw archives and raw images are read-only inputs. Regenerated point sets and
HDF5 files belong in their registered derived-data directories.
