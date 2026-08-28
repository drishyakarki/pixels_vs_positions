# Legacy build scripts

Superseded by `../new/`. Kept because earlier results were produced with them,
and because `pff_to_soccernet_gar.py` defines the SN-GAR label set that every
later generation reproduces.

Not the build path for new datasets.

## `pff_to_soccernet_gar.py`

The original conversion. Reads the source event stream and emits **94,285
events** over the 64 games, with no priority resolution and no alignment
filter, so one instant can carry several labels.

This file is the correctness reference. `../new/sngar_events.py` carries its
`extract_annotations` rules unchanged, and the resulting event set was checked
event-for-event across all 64 games.

## `create_gar_dataset.py`

Builds the GAR **classification** dataset: fixed-length clips centred on each
annotated event, as tracking windows and/or frame windows. A different task
from action spotting — clip in, one label out.

## `create_action_spotting_dataset.py`

The first action-spotting builder. Added the two stages that turn a raw label
stream into a spotting dataset:

- **priority resolution** — collapses each `position_ms` to one label via
  `LABEL_PRIORITY`, since the task is single-label. 94,285 → 89,322.
- **alignment** — drops events whose nearest tracking row is further than
  `--tolerance-ms` away, because they cannot be localised. At 10 ms,
  89,322 → **87,939**.

Its companion `sync_video_events_from_tracking.py` copied the tracking event
list onto the video dataset so the two modalities shared ground truth.

### Why it was replaced

1. **The sync step could drift.** Ground truth lived in two places and had to
   be kept in step by hand; when it was not, the two modalities carried
   different event sets, which a modality comparison would attribute to the
   modality. `../new/` writes both from one event list in a single pass.

2. **Defaults did not match the documentation.** The recorded contract and
   `parser.set_defaults` disagreed, so the documented invocation did not build
   the dataset the documentation described.

3. **Output was far larger than its payload.** Parquets were written
   uncompressed in a single row group (~0.9 GB per game); the video output
   carried tracking parquets it never reads, left behind by the alignment
   step; and loader caches accumulated inside the dataset tree.

The label rules were never the problem, which is why they were carried across
unchanged.
