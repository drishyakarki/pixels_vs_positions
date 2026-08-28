"""Build the SN-GAR action-spotting dataset from raw PFF FC data.

Canonical invocation (reproduces the blessed dataset exactly, including
every default):

    python create_action_spotting_dataset.py --modality tracking \
        --events-dir RawEventsData --tracking-dir PlayerPoseTracking \
        --output-dir sngar-spotting-tracking --num-workers 32

Inputs
    RawEventsData/<game_id>.json          PFF event stream (one JSON list per game)
    PlayerPoseTracking/<game_id>.jsonl.bz2  ~30 Hz tracking frames

Outputs (per split train/valid/test, split by alphabetical game order 45/9/10)
    <out>/<split>/videos/<game_id>.parquet   whole-match tracking table
    <out>/annotations_<split>.json           OSL v2 action_spotting annotations

Dataset contract (why the defaults are what they are):
  * Label extraction mirrors the original SoccerNet-GAR conversion
    (pixels_vs_positions/utils/pff_to_soccernet_gar.py) rule for rule and
    must yield the same 94,285 events over the 64 games.
  * deduplicate_events=True: the task is one event per instant. PFF emits
    several labels for a single moment (a throw-in is also a high ball, a
    headed shot is both HEADER and SHOT); LABEL_PRIORITY selects the
    intended one. 94,285 extracted -> 89,322 after dedup.
  * tolerance_ms=34 (one native frame period): drops only events with
    genuinely no tracking coverage (pre-kickoff / half-time / post-match),
    89,322 -> 88,380 kept. The old 10 ms was tighter than half a frame
    period and rejected perfectly aligned events; pass --tolerance-ms 10
    to reproduce the historical 87,939-event build exactly.
  * dedupe_video_time_ms=True: PFF occasionally emits two frames with the
    same videoTimeMs; keeping the first (after a stable sort by
    videoTimeMs, frameNum) gives a monotone clock. The live parquets were
    built this way (regen_tracking_parquets.py, 2026-07-31).
"""

import os
import bz2
import json
import shutil
import argparse
import concurrent.futures
import multiprocessing as mp
from collections import defaultdict
from datetime import datetime

import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return iterable if iterable is not None else range(total or 0)


SPLITS = {
    "train": (0, 45),
    "valid": (45, 54),
    "test": (54, 64),
}

LABELS = [
    "PASS", "HEADER", "HIGH PASS", "OUT", "CROSS",
    "THROW IN", "SHOT", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL",
]

LABEL_PRIORITY = {
    "PASS": 0,
    "HIGH PASS": 1,
    "OUT": 2,
    "CROSS": 3,
    "SHOT": 4,
    "HEADER": 5,
    "PLAYER SUCCESSFUL TACKLE": 6,
    "THROW IN": 7,
    "FREE KICK": 8,
    "GOAL": 9,
}

POSITION_GROUPS = {
    "GK": "GK",
    "LCB": "DEF", "RCB": "DEF", "MCB": "DEF", "LB": "DEF", "RB": "DEF", "LWB": "DEF", "RWB": "DEF",
    "CM": "MID", "AM": "MID", "DM": "MID", "LM": "MID", "RM": "MID",
    "CF": "FWD", "LW": "FWD", "RW": "FWD",
}

GAME_EVENT_KEYS = ["game_event_type", "player_name", "player_id", "team_id", "home_team", "video_url"]

DEFAULT_OUTPUT_DIRS = {
    "tracking": "sngar-spotting-tracking",
    "video": "sngar-spotting-video",
}


def build_position_mapping(jsonl_path):
    position_map = defaultdict(lambda: defaultdict(lambda: None))
    # home/away team ids are static for a game; resolve them once here so
    # positions can be applied to EVERY frame's players, not only the sparse
    # frames that happen to carry a game_event.
    home_team_id = None
    away_team_id = None

    with bz2.open(jsonl_path, "rt") as f:
        for line in f:
            try:
                frame = json.loads(line)
                game_event = frame.get("game_event")

                if game_event and isinstance(game_event, dict):
                    team_id = game_event.get("team_id")
                    shirt_num = game_event.get("shirt_number")
                    position = game_event.get("position_group_type")

                    if team_id and shirt_num and position:
                        position_map[str(team_id)][str(shirt_num)] = position

                    if team_id:
                        if game_event.get("home_team"):
                            home_team_id = team_id
                        else:
                            away_team_id = team_id
            except Exception:
                continue

    return dict(position_map), home_team_id, away_team_id


def add_positions_to_players(players_list, team_id, position_map):
    if not players_list or not isinstance(players_list, list):
        return players_list

    team_positions = position_map.get(str(team_id), {})

    for player in players_list:
        if isinstance(player, dict):
            jersey = str(player.get("jerseyNum", ""))
            position = team_positions.get(jersey)
            player["position"] = position if position else None
            player["positionGroup"] = POSITION_GROUPS.get(position) if position else None

    return players_list


def flatten_frame(frame, position_map, home_team_id=None, away_team_id=None):
    flat = {
        "videoTimeMs": frame.get("videoTimeMs"),
        "frameNum": frame.get("frameNum"),
        "period": frame.get("period"),
        "game_event_id": frame.get("game_event_id"),
        "possession_event_id": frame.get("possession_event_id"),
    }

    game_event = frame.get("game_event", {})

    # home_team_id/away_team_id are the game-static ids resolved in
    # build_position_mapping; fall back to this frame's game_event only if
    # they were not supplied (keeps the function usable standalone).
    if home_team_id is None and away_team_id is None and isinstance(game_event, dict):
        if game_event.get("home_team"):
            home_team_id = game_event.get("team_id")
        else:
            away_team_id = game_event.get("team_id")

    if isinstance(game_event, dict):
        for key in GAME_EVENT_KEYS:
            flat[key] = game_event.get(key, "")
    else:
        for key in GAME_EVENT_KEYS:
            flat[key] = ""

    possession_event = frame.get("possession_event", {})
    if isinstance(possession_event, dict):
        flat["possession_event_type"] = possession_event.get("possession_event_type", "")
    else:
        flat["possession_event_type"] = ""

    home_players = frame.get("homePlayers", [])
    away_players = frame.get("awayPlayers", [])

    if home_team_id:
        home_players = add_positions_to_players(home_players, home_team_id, position_map)
    if away_team_id:
        away_players = add_positions_to_players(away_players, away_team_id, position_map)

    flat["homePlayers"] = json.dumps(home_players if home_players else [])
    flat["homePlayersSmoothed"] = json.dumps(frame.get("homePlayersSmoothed", []))
    flat["awayPlayers"] = json.dumps(away_players if away_players else [])
    flat["awayPlayersSmoothed"] = json.dumps(frame.get("awayPlayersSmoothed", []))
    flat["balls"] = json.dumps(frame.get("balls", []))
    flat["ballsSmoothed"] = json.dumps(frame.get("ballsSmoothed", []))

    return flat


def convert_jsonl_to_parquet(jsonl_path, parquet_path, dedupe_video_time_ms):
    position_map, home_team_id, away_team_id = build_position_mapping(jsonl_path)
    frames = []

    with bz2.open(jsonl_path, "rt") as f:
        for line in f:
            try:
                frame = json.loads(line)
                frames.append(
                    flatten_frame(frame, position_map, home_team_id, away_team_id)
                )
            except json.JSONDecodeError:
                continue

    df = pd.DataFrame(frames)
    original_rows = len(df)

    int_columns = ["frameNum", "period", "game_event_id", "possession_event_id"]
    for col in int_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype("int32")

    float_columns = ["videoTimeMs"]
    for col in float_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    string_columns = [col for col in df.columns if col not in int_columns + float_columns]
    for col in string_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    removed_duplicate_time_rows = 0
    if dedupe_video_time_ms and "videoTimeMs" in df.columns:
        before = len(df)
        df = df.sort_values(["videoTimeMs", "frameNum"], ascending=[True, True]).drop_duplicates(
            subset=["videoTimeMs"],
            keep="first",
        ).reset_index(drop=True)
        removed_duplicate_time_rows = before - len(df)

    df.to_parquet(parquet_path, engine="pyarrow", compression=None, index=False)
    return original_rows, len(df), removed_duplicate_time_rows


def extract_expanded_annotations(events_path):
    with open(events_path, "r") as f:
        data = json.load(f)

    annotations = []

    for event in data:
        labels = []

        possession = event.get("possessionEvents", {})
        event_type = possession.get("possessionEventType", "")
        body_type = possession.get("bodyType", "")

        if event_type == "PA":
            if body_type == "HE":
                labels.append("HEADER")
            elif possession.get("ballHeightType") == "A":
                labels.append("HIGH PASS")
            elif possession.get("passType") == "H":
                labels.append("THROW IN")
            else:
                labels.append("PASS")

        elif event_type == "CR":
            labels.append("CROSS")

        elif event_type == "SH":
            if body_type == "HE":
                labels.append("HEADER")
            labels.append("SHOT")
            if possession.get("shotOutcomeType") == "G":
                labels.append("GOAL")

        elif event_type == "CH":
            if possession.get("challengeWinnerPlayerId"):
                labels.append("PLAYER SUCCESSFUL TACKLE")

        elif event_type == "CL" and body_type == "HE":
            labels.append("HEADER")

        game_events = event.get("gameEvents", {})
        if game_events.get("gameEventType") == "OUT":
            labels.append("OUT")

        setpiece = game_events.get("setpieceType", "")
        if setpiece == "T":
            labels.append("THROW IN")
        elif setpiece == "F":
            labels.append("FREE KICK")

        for label in labels:
            if label in LABELS:
                annotation = {
                    "head": "action",
                    "label": label,
                    "position_ms": int(event.get("eventTime", 0) * 1000),
                    "gameTime": f"{game_events.get('period', 1)} - {game_events.get('startFormattedGameClock', '00:00')}",
                    "team": "home" if game_events.get("homeTeam", False) else "away",
                    "visibility": "visible",
                }
                annotations.append(annotation)

    return sorted(annotations, key=lambda x: x["position_ms"])


def deduplicate_annotations(annotations):
    """Keep one annotation per timestamp, ranked by LABEL_PRIORITY.

    ON by default: the task is defined as one event per instant. PFF emits
    several labels for a single moment (a throw-in is also a high ball; a
    free kick is also a pass; a headed shot is both HEADER and SHOT), and
    LABEL_PRIORITY picks the intended one.

    Consequence to be aware of when reading per-class results: this is lossy
    across labels. HIGH PASS retains 89 of 2697 events (the rest are
    throw-ins) and SHOT 1042 of 1559 (headed shots and goals outrank it), so
    those classes are sparse by construction rather than by data quality.
    Pass --no-event-dedup to keep every label instead.
    """
    by_position = defaultdict(list)
    for ann in annotations:
        by_position[ann["position_ms"]].append(ann)

    deduped = []
    for position_ms in sorted(by_position.keys()):
        candidates = by_position[position_ms]
        if len(candidates) == 1:
            deduped.append(candidates[0])
        else:
            best = max(candidates, key=lambda a: LABEL_PRIORITY.get(a["label"], -1))
            deduped.append(best)

    return deduped


def filter_aligned_annotations(annotations, parquet_path, tolerance_ms):
    if not annotations:
        return annotations, 0

    tracking_df = pd.read_parquet(parquet_path, columns=["videoTimeMs", "frameNum"]).sort_values(
        ["videoTimeMs", "frameNum"], ascending=[True, True]
    ).reset_index(drop=True)

    kept = []
    skipped = 0

    for ann in annotations:
        position_ms = ann["position_ms"]
        time_diff = (tracking_df["videoTimeMs"] - position_ms).abs()
        closest_idx = time_diff.idxmin()

        if time_diff.loc[closest_idx] > tolerance_ms:
            skipped += 1
            continue

        kept.append(ann)

    return kept, skipped


def copy_video(src, dst, mode, overwrite):
    if os.path.exists(dst):
        if overwrite:
            os.remove(dst)
        else:
            return

    if mode == "symlink":
        try:
            os.symlink(os.path.abspath(src), dst)
            return
        except OSError:
            pass

    shutil.copy2(src, dst)


def assign_splits(input_dir, suffix):
    files = sorted(f for f in os.listdir(input_dir) if f.endswith(suffix))
    split_map = {}

    for idx, filename in enumerate(files):
        game_id = filename[:-len(suffix)]
        for split, (start, end) in SPLITS.items():
            if start <= idx < end:
                split_map[game_id] = (split, idx)
                break

    return split_map


def build_tasks(args, modality, output_dir):
    split_source_dir = args.tracking_dir if args.split_source == "tracking" else args.video_dir
    split_suffix = ".jsonl.bz2" if args.split_source == "tracking" else ".mp4"
    split_map = assign_splits(split_source_dir, split_suffix)

    tasks = []
    for game_id, (split, order) in split_map.items():
        if split not in args.splits:
            continue

        jsonl_path = os.path.join(args.tracking_dir, f"{game_id}.jsonl.bz2")
        events_path = os.path.join(args.events_dir, f"{game_id}.json")
        video_path = os.path.join(args.video_dir, f"{game_id}.mp4") if args.video_dir else None

        needs_tracking = modality == "tracking" or args.align
        needs_video = modality == "video"

        if needs_tracking and not os.path.exists(jsonl_path):
            print(f"{split}/{game_id}: missing tracking jsonl, skipping")
            continue

        if not os.path.exists(events_path):
            print(f"{split}/{game_id}: missing events json, using empty event list")

        if needs_video and (not video_path or not os.path.exists(video_path)):
            print(f"{split}/{game_id}: missing video mp4, skipping")
            continue

        tasks.append({
            "game_id": game_id,
            "split": split,
            "order": order,
            "jsonl_path": jsonl_path,
            "events_path": events_path,
            "video_path": video_path,
            "output_dir": output_dir,
            "modality": modality,
            "align": args.align,
            "tolerance_ms": args.tolerance_ms,
            "deduplicate_events": args.deduplicate_events,
            "dedupe_video_time_ms": args.dedupe_video_time_ms,
            "copy_mode": args.copy_mode,
            "overwrite": args.overwrite,
            "fps": args.fps,
        })

    return tasks


def process_one(task):
    game_id = task["game_id"]
    split = task["split"]
    split_videos_dir = os.path.join(task["output_dir"], split, "videos")
    os.makedirs(split_videos_dir, exist_ok=True)

    inputs = []
    parquet_path = os.path.join(split_videos_dir, f"{game_id}.parquet")
    original_frame_rows = 0
    final_frame_rows = 0
    duplicate_video_time_rows_removed = 0

    if task["modality"] == "tracking" or task["align"]:
        if task["overwrite"] or not os.path.exists(parquet_path):
            original_frame_rows, final_frame_rows, duplicate_video_time_rows_removed = convert_jsonl_to_parquet(
                task["jsonl_path"],
                parquet_path,
                task["dedupe_video_time_ms"],
            )
        else:
            df = pd.read_parquet(parquet_path, columns=["videoTimeMs"])
            original_frame_rows = len(df)
            final_frame_rows = len(df)
            duplicate_video_time_rows_removed = 0

    if task["modality"] == "tracking":
        inputs.append({
            "type": "tracking_parquet",
            "path": f"{split}/videos/{game_id}.parquet",
            "fps": task["fps"],
        })

    if task["modality"] == "video":
        mp4_path = os.path.join(split_videos_dir, f"{game_id}.mp4")
        copy_video(task["video_path"], mp4_path, task["copy_mode"], task["overwrite"])
        inputs.append({
            "type": "video_mp4",
            "path": f"{split}/videos/{game_id}.mp4",
            "fps": task["fps"],
        })

    if os.path.exists(task["events_path"]):
        annotations = extract_expanded_annotations(task["events_path"])
    else:
        annotations = []

    n_extracted = len(annotations)

    if task["deduplicate_events"]:
        annotations = deduplicate_annotations(annotations)

    n_after_dedup = len(annotations)

    if task["align"]:
        annotations, n_unaligned = filter_aligned_annotations(annotations, parquet_path, task["tolerance_ms"])
    else:
        n_unaligned = 0

    entry = {
        "game_id": game_id,
        "split": split,
        "inputs": inputs,
        "events": annotations,
    }

    return {
        "split": split,
        "order": task["order"],
        "game_id": game_id,
        "entry": entry,
        "n_extracted": n_extracted,
        "n_deduped": n_extracted - n_after_dedup,
        "n_unaligned": n_unaligned,
        "original_frame_rows": original_frame_rows,
        "final_frame_rows": final_frame_rows,
        "duplicate_video_time_rows_removed": duplicate_video_time_rows_removed,
    }


def run_tasks(tasks, num_workers):
    if num_workers > 1:
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(process_one, task) for task in tasks]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="games"):
                results.append(future.result())
        return results

    return [process_one(task) for task in tqdm(tasks, total=len(tasks), desc="games")]


def write_split(split, results, args, modality, output_dir):
    results = sorted(results, key=lambda r: r["order"])
    data = [r["entry"] for r in results]

    label_counts = defaultdict(int)
    for r in results:
        for event in r["entry"]["events"]:
            label_counts[event["label"]] += 1

    annotation = {
        "version": "2.0",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "task": "action_spotting",
        "dataset_name": f"{args.dataset_name}_{modality}_{split}",
        "metadata": {
            "source": args.source,
            "created_by": args.created_by,
            "split": split,
            "modality": modality,
            "aligned": args.align,
            "tolerance_ms": args.tolerance_ms,
            "deduplicated_events": args.deduplicate_events,
            "dedupe_video_time_ms": args.dedupe_video_time_ms,
        },
        "labels": {
            "action": {
                "type": "single_label",
                "labels": LABELS,
            }
        },
        "data": data,
    }

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"annotations_{split}.json")
    with open(out_path, "w") as f:
        json.dump(annotation, f, indent=2)

    return {
        "n_games": len(results),
        "label_counts": dict(label_counts),
        "total_events": sum(label_counts.values()),
        "total_deduped": sum(r["n_deduped"] for r in results),
        "total_unaligned": sum(r["n_unaligned"] for r in results),
        "original_frame_rows": sum(r["original_frame_rows"] for r in results),
        "final_frame_rows": sum(r["final_frame_rows"] for r in results),
        "duplicate_video_time_rows_removed": sum(r["duplicate_video_time_rows_removed"] for r in results),
    }


def print_stats(stats_by_split, title):
    splits = [s for s in SPLITS if s in stats_by_split]
    if not splits:
        print("no splits processed")
        return

    width = 34
    header = f"{'label':<{width}}" + "".join(f"{split:>12}" for split in splits) + f"{'total':>12}"
    print("\n" + "=" * len(header))
    print(title)
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for label in LABELS:
        total = 0
        row = f"{label:<{width}}"
        for split in splits:
            count = stats_by_split[split]["label_counts"].get(label, 0)
            row += f"{count:>12}"
            total += count
        print(row + f"{total:>12}")

    print("-" * len(header))
    for name, key in [
        ("TOTAL EVENTS", "total_events"),
        ("GAMES", "n_games"),
        ("EVENT DEDUPED", "total_deduped"),
        ("UNALIGNED REMOVED", "total_unaligned"),
        ("FRAME ROWS BEFORE DEDUPE", "original_frame_rows"),
        ("FRAME ROWS AFTER DEDUPE", "final_frame_rows"),
        ("VIDEO TIME ROWS REMOVED", "duplicate_video_time_rows_removed"),
    ]:
        total = 0
        row = f"{name:<{width}}"
        for split in splits:
            value = stats_by_split[split][key]
            row += f"{value:>12}"
            total += value
        print(row + f"{total:>12}")

    print("=" * len(header))


def output_plan(args):
    if args.modality == "tracking":
        return [("tracking", args.output_dir or args.tracking_output_dir or DEFAULT_OUTPUT_DIRS["tracking"])]

    if args.modality == "video":
        return [("video", args.output_dir or args.video_output_dir or DEFAULT_OUTPUT_DIRS["video"])]

    tracking_output = args.tracking_output_dir or DEFAULT_OUTPUT_DIRS["tracking"]
    video_output = args.video_output_dir or DEFAULT_OUTPUT_DIRS["video"]

    if args.output_dir:
        tracking_output = args.tracking_output_dir or f"{args.output_dir}-tracking"
        video_output = args.video_output_dir or f"{args.output_dir}-video"

    return [("tracking", tracking_output), ("video", video_output)]


def parse_args():
    parser = argparse.ArgumentParser(description="Build action spotting data from raw jsonl.bz2 tracking, event JSON, and optional video")
    parser.add_argument("--modality", choices=["tracking", "video", "both"], default="both")
    parser.add_argument("--events-dir", required=True)
    parser.add_argument("--tracking-dir", required=True)
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tracking-output-dir", default=None)
    parser.add_argument("--video-output-dir", default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    # One native frame period (~33.4 ms at 30 Hz). A tolerance below half a
    # period (the old 10 ms) rejects events that are in fact perfectly
    # aligned - the nearest row can be up to ~16.7 ms away by construction.
    # At 34 ms only events with genuinely no tracking coverage are dropped
    # (before kick-off, inside the half-time gap), and the count plateaus.
    parser.add_argument("--tolerance-ms", type=float, default=34.0)
    parser.add_argument("--no-align", dest="align", action="store_false")
    parser.add_argument("--no-event-dedup", dest="deduplicate_events", action="store_false")
    parser.add_argument("--event-dedup", dest="deduplicate_events", action="store_true")
    parser.add_argument("--dedupe-video-time-ms", dest="dedupe_video_time_ms", action="store_true")
    parser.add_argument("--no-dedupe-video-time-ms", dest="dedupe_video_time_ms", action="store_false")
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--split-source", choices=["tracking", "video"], default="tracking")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS.keys()))
    parser.add_argument("--num-workers", type=int, default=max(1, mp.cpu_count() - 2))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--source", default="PFF-FC")
    parser.add_argument("--created-by", default="Drishya Karki")
    parser.add_argument("--dataset-name", default="action_spotting")
    # Defaults ARE the dataset contract (see module docstring): event dedup ON
    # (one event per timestamp, by design) and videoTimeMs dedup on to match
    # the live parquets' provenance.
    parser.set_defaults(align=True, deduplicate_events=True, dedupe_video_time_ms=True)
    args = parser.parse_args()

    if args.modality in ("video", "both") and (not args.video_dir or not os.path.isdir(args.video_dir)):
        parser.error("--video-dir is required and must exist when --modality video or --modality both")

    if args.split_source == "video" and (not args.video_dir or not os.path.isdir(args.video_dir)):
        parser.error("--video-dir is required and must exist when --split-source video")

    return args


def main():
    args = parse_args()
    plans = output_plan(args)

    for modality, output_dir in plans:
        tasks = build_tasks(args, modality, output_dir)

        if not tasks:
            print(f"{modality}: no games to process")
            continue

        print(f"\nprocessing {len(tasks)} games for modality={modality}, output_dir={output_dir}, workers={args.num_workers}")
        if args.dedupe_video_time_ms:
            print("duplicate videoTimeMs experiment enabled: keeping first row after sort by videoTimeMs, frameNum")

        results = run_tasks(tasks, args.num_workers)

        by_split = defaultdict(list)
        for result in results:
            by_split[result["split"]].append(result)

        stats_by_split = {}
        for split in SPLITS:
            if split in by_split:
                stats_by_split[split] = write_split(split, by_split[split], args, modality, output_dir)
                stats = stats_by_split[split]
                print(
                    f"{modality}/{split}: {stats['n_games']} games, {stats['total_events']} events "
                    f"({stats['total_deduped']} event-deduped, {stats['total_unaligned']} unaligned removed, "
                    f"{stats['duplicate_video_time_rows_removed']} videoTimeMs duplicate rows removed)"
                )

        print_stats(stats_by_split, f"ACTION SPOTTING DATASET STATISTICS ({modality})")


if __name__ == "__main__":
    main()
    