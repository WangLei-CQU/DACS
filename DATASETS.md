# Included Processed Data

The package contains processed signal arrays and integer labels for DSADS,
PAMAP2, USC-HAD, and WESAD. It does not contain raw participant recordings or
personal names. Arrays are copied without modifying their contents; exact
shapes, dtypes, byte sizes, and SHA256 checksums are in `data/manifest.json`.

| Data files | Signal shape `(samples, channels, time)` | Label columns |
| --- | --- | --- |
| `data/dsads/dsads_*.npy` | `(45600, 9, 125)` | class, participant, position |
| `data/pamap/pamap_*.npy` | `(47759, 9, 200)` | class, participant, position |
| `data/usc/usc_*.npy` | `(27205, 6, 200)` | class, participant, unused third column |
| `data/wesad/wesad_*.npy` | `(14887, 8, 200)` | class, participant, unused third column |
| `data/xtime/pamap/pamap_*.npy` | `(12291, 27, 200)` | class, temporal domain |
| `data/xtime/wesad/wesad_*.npy` | `(14887, 8, 200)` | class, temporal domain |

The suffix `_x.npy` denotes signals and `_y.npy` denotes labels. All target IDs
are zero-based native grouped-domain IDs, not guessed anatomical position
names. The configuration JSON files specify the exact label columns and
participant group memberships.
The unused third columns of USC-HAD and WESAD are constant zero in these
arrays; no unverified anatomical or recording meaning is assigned to them.

## Partition Semantics

For Cross-People, the held-out participant group is the target domain. Within
each remaining source group, raw participant IDs are sorted and permuted with
`numpy.random.default_rng(seed + grouped_domain_id)`. The source-training and
source-validation participants are separated before profiling. For a source
group containing `m` participants, the training participant count is
`max(1, min(floor(m * (1 - validation_ratio)), m - 1))`. The requested validation
ratio is 0.2; the effective validation fraction therefore need not be exactly
20 percent of samples.

For Cross-Position and Cross-Temporal, the held-out native domain is the target.
The remaining source-domain IDs are permuted deterministically, and whole
source domains are allocated to training or validation. Validation is not a
random target-domain sample split.

Source validation may concatenate several source-validation subsets. Counts
refer to stored samples, not numbers of domains. The run's `split_indices.npz`
and `split_audit.json` make the actual membership and index-disjointness
inspectable. These checks establish disjointness of stored sample IDs; they do
not establish that all windows originate from nonoverlapping raw recording
intervals. The supplied temporal-domain arrays do not include a complete raw
timestamp/recording lineage. This package preserves their supplied domain
assignments rather than asserting an unverified raw-interval separation.

Floating-point signals are converted to float32 when used. Sample-wise,
channel-wise temporal standardization is part of the model. No preprocessing
statistics are estimated jointly from source and target data. Lag profiles are
estimated only from source-training samples, not the source-validation or
target samples.

## Original Dataset Sources and Terms

- DSADS: https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities
- PAMAP2: https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
- USC-HAD: https://sipi.usc.edu/had/
- WESAD: https://ubicomp.eti.uni-siegen.de/home/datasets/wesad.html

Dataset rights and attribution requirements remain with the original dataset
providers. Inclusion of these processed arrays does not grant a new license
over the underlying datasets. Consult the originating dataset terms before
redistribution or use outside the permitted research scope. This package does
not relicense third-party data.
