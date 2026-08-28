# Dataset build utilities

Scripts that turn raw event and tracking data into the SoccerNet-GAR datasets,
split into what is current and what produced the earlier builds.

```
utils/
├── new/       the current pipeline
└── legacy/    superseded, kept for reference
```

## Lineage

The three generations are not independent rewrites. Each one wraps the
previous generation's label rules, which is why event sets stay comparable
across builds.

| generation | script | output |
|---|---|---|
| 1 | `legacy/pff_to_soccernet_gar.py` | the original conversion: 94,285 events, all labels kept, no alignment filter |
| 2 | `legacy/create_action_spotting_dataset.py` | added priority resolution and the alignment filter, giving 87,939 events |
| 3 | `new/build_sngar_spotting.py` | the published release: the same 87,939 events, both modalities in one pass, compressed and verified |

The label-mapping rules have not changed across the three. Generation 3 carries
them in `new/sngar_events.py`, taken from generation 2, which reproduces
generation 1 event-for-event across all 64 games.

## Published datasets

| repo | size |
|---|---|
| `OpenSportsLab/SNGAR-Action-Spotting-Tracking` | 3.0 GB |
| `OpenSportsLab/SNGAR-Action-Spotting-Video` | 28.2 GB |

Both gated, 87,939 events, identical ground truth across the two modalities.

## Usage

```bash
# build both modalities; every default is contractual, so this reproduces
# the published dataset exactly (~11 min on 24 workers)
python utils/new/build_sngar_spotting.py \
    --events-dir   <data-root>/RawEventsData \
    --tracking-dir <data-root>/PlayerPoseTracking \
    --video-dir    <data-root>/224p \
    --out-root     release \
    --num-workers  24

# check the result against the contract
python utils/new/verify_sngar_spotting.py --out-root release

# inspect the upload plan, then publish
python utils/new/push_sngar_spotting.py --out-root release
python utils/new/push_sngar_spotting.py --out-root release --yes
```

`new/README.md` documents the flags and the reasoning behind each default.
`legacy/README.md` describes what the earlier scripts did.
