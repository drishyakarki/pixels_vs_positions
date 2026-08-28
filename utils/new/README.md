# SN-GAR action spotting — current build

Builds the published action-spotting dataset pair from raw event and tracking
data.

| file | role |
|---|---|
| `build_sngar_spotting.py` | the builder, and the entry point |
| `sngar_events.py` | event extraction and frame flattening — the label rules |
| `sngar_dataset_card.py` | renders each repo's `README.md` |
| `verify_sngar_spotting.py` | checks a built release against the contract |
| `push_sngar_spotting.py` | publishes to the Hugging Face Hub |
| `build_soccernet_gar_action_spotting.py` | separate path: GAR clip manifests → spotting annotations |

## Inputs

```
<data-root>/
├── RawEventsData/       # one .json per game, source event stream
├── PlayerPoseTracking/  # one .jsonl.bz2 per game, ~29.97 Hz tracking
└── 224p/                # one .mp4 per game, 398x224 broadcast video
```

64 games. Splits are 45 / 9 / 10, assigned by string-sorted game id.

## Output

```
release/
├── sngar-action-spotting-tracking/
│   ├── annotations_{train,valid,test}.json
│   ├── {train,valid,test}/videos/<game_id>.parquet   zstd-9, 50k row groups
│   ├── README.md
│   └── MANIFEST.sha256
└── sngar-action-spotting-video/
    ├── annotations_{train,valid,test}.json           identical events
    ├── {train,valid,test}/videos/<game_id>.mp4
    ├── README.md
    └── MANIFEST.sha256
```

## The contract

```
94,285   extracted
-4,963   resolved to one label per instant
-1,383   dropped as unalignable
=======
87,939   final    train 62,159 · valid 12,091 · test 13,689
```

| setting | default | reason |
|---|---|---|
| one label per instant | on | the task is single-label; `LABEL_PRIORITY` selects one where several labels land on the same millisecond |
| `--tolerance-ms` | 10.0 | reproduces the historical event count (see below) |
| `--dedupe-video-time-ms` | on | the source repeats `videoTimeMs`; removing repeats makes the clock strictly monotone |
| `--align` | on | tracking cannot localise events outside its coverage |
| `--compression` | zstd-9 | ~62 GB → 2.9 GB, transparent to readers |
| splits | 45 / 9 / 10 | string-sorted by game id |

### On the tolerance

10 ms is narrower than half a native frame period. The tracking clock ticks
every ~33.4 ms, so an event timestamped at an arbitrary millisecond can be up
to 16.69 ms from the nearest row and still be correctly aligned.

At 10 ms the build therefore drops **441 correctly-aligned events** — median
gap 13.62 ms, 404 of them within half a period. `--tolerance-ms 34` keeps them,
giving 88,380.

10 ms is kept deliberately, to match the historical count. Recorded here so the
441 are not later read as data loss.

## Design notes

**Ground truth is shared by construction.** Both modalities' annotations are
written from one in-memory event list in a single pass, so there is no second
copy to fall out of step.

**The label rules are not modified.** `sngar_events.py` is taken unchanged from
the previous generation, itself checked event-for-event against
`../legacy/pff_to_soccernet_gar.py` across all 64 games. Changing a rule
changes the dataset and breaks comparability with earlier results.

**The video modality ships mp4 only.** Aligning events needs the tracking
clock, but that clock is held in memory rather than written beside the videos.

**The source `video_url` column is dropped**, since no loader reads it.
`--keep-video-url` retains it.

**Loader caches never ship.** `<game>.parquet.features.npy`, `.positions.npy`
and `.times.npy` are written beside each parquet on first access; they are
build artifacts and the upload excludes them.

## Known properties of the data

Characteristics of the source, not defects:

- **The tracking clock is not the wall clock.** `videoTimeMs` starts 40–211 s
  into the broadcast and every game has coverage gaps. A parquet row index is
  not linear in time — `row_index / fps` is not a timestamp. Read time from
  `videoTimeMs`.
- **The mp4s run at 29.97 fps**, not the 30.0 the annotations declare. Seek by
  milliseconds; a hardcoded 30 drifts several seconds by full time.
- **Ball coverage is 53–79% of frames** (mean 68%), rising to 93% at event
  frames.
- **Three games have extra time** (`10506`, `10508`, `10517`), `period` 1–4.

## Usage

Build both modalities. Every default is contractual, so this reproduces the
published dataset exactly (~11 min on 24 workers):

```bash
python build_sngar_spotting.py \
    --events-dir   <data-root>/RawEventsData \
    --tracking-dir <data-root>/PlayerPoseTracking \
    --video-dir    <data-root>/224p \
    --out-root     release \
    --num-workers  24
```

Re-derive annotations against parquets already on disk. `--event-dedup` and
`--tolerance-ms` affect only the annotation JSONs, so changing either needs no
full rebuild (~2 min):

```bash
python build_sngar_spotting.py --out-root release --annotations-only \
    --events-dir   <data-root>/RawEventsData \
    --tracking-dir <data-root>/PlayerPoseTracking
```

Re-render the dataset cards and checksums only (seconds):

```bash
python build_sngar_spotting.py --out-root release --cards-only
```

Build one modality, or a few games as a smoke test:

```bash
python build_sngar_spotting.py --modality tracking ...
python build_sngar_spotting.py --games 3841 3850 ...
```

Verify. The fast pass checks event totals, cross-modality agreement, one label
per instant, annotation shape, payload completeness and manifest coverage;
`--deep` also reads every parquet to confirm the clock is monotone and every
event lands within tolerance, then re-hashes every file:

```bash
python verify_sngar_spotting.py --out-root release
python verify_sngar_spotting.py --out-root release --deep
```

Publish. Dry run unless `--yes`; every file is re-hashed against
`MANIFEST.sha256` before anything is sent, and repos are gated before being
made public:

```bash
python push_sngar_spotting.py --out-root release
python push_sngar_spotting.py --out-root release --yes
```

Exit codes make verification usable as a gate:

```bash
python verify_sngar_spotting.py --out-root release --deep \
    && python push_sngar_spotting.py --out-root release --yes
```
