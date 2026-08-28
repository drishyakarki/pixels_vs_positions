import os
import json
import argparse
from datetime import datetime
from collections import defaultdict
import concurrent.futures
import multiprocessing as mp

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, total=None, desc=None, **kwargs):
        return iterable if iterable is not None else range(total or 0)


SPLITS = ["train", "valid", "test"]

LABELS = [
    "PASS", "HEADER", "HIGH PASS", "OUT", "CROSS",
    "THROW IN", "SHOT", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL",
]


def load_spotting_split(spotting_dir, split):
    with open(os.path.join(spotting_dir, f"annotations_{split}.json"), "r") as f:
        data = json.load(f)

    labels = data.get("labels", {}).get("action", {}).get("labels", LABELS)
    entries = []

    for item in data["data"]:
        game_id = item.get("game_id")
        if not game_id:
            first_input = item.get("inputs", [{}])[0]
            game_id = os.path.splitext(os.path.basename(first_input.get("path", "")))[0]

        entries.append({
            "game_id": game_id,
            "inputs": item.get("inputs", []),
            "events": item.get("events", []),
        })

    return entries, labels


def find_input_path(entry, base_dir, input_type):
    for item in entry.get("inputs", []):
        if item.get("type") == input_type:
            return os.path.join(base_dir, item["path"])
    return None


def resolve_tracking_path(entry, spotting_dir, tracking_dir, split):
    base_dir = tracking_dir if tracking_dir else spotting_dir
    from_entry = find_input_path(entry, base_dir, "tracking_parquet")
    if from_entry and os.path.exists(from_entry):
        return from_entry

    game_id = entry["game_id"]
    candidates = [
        os.path.join(base_dir, split, "videos", f"{game_id}.parquet"),
        os.path.join(base_dir, split, f"{game_id}.parquet"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return candidates[0]


def resolve_video_path(entry, spotting_dir, video_dir, split):
    base_dir = video_dir if video_dir else spotting_dir
    from_entry = find_input_path(entry, base_dir, "video_mp4")
    if from_entry and os.path.exists(from_entry):
        return from_entry

    game_id = entry["game_id"]
    candidates = [
        os.path.join(base_dir, split, "videos", f"{game_id}.mp4"),
        os.path.join(base_dir, split, f"{game_id}.mp4"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return candidates[0]


def sorted_tracking_table(parquet_path, columns=None):
    if columns:
        df = pd.read_parquet(parquet_path, columns=columns)
    else:
        df = pd.read_parquet(parquet_path)

    return df.sort_values(["videoTimeMs", "frameNum"], ascending=[True, True]).reset_index(drop=True)


def nearest_index_from_times(times, position_ms):
    idx = int(np.searchsorted(times, position_ms, side="left"))

    if idx <= 0:
        return 0, float(abs(times[0] - position_ms))

    if idx >= len(times):
        last = len(times) - 1
        return last, float(abs(times[last] - position_ms))

    left_gap = abs(times[idx - 1] - position_ms)
    right_gap = abs(times[idx] - position_ms)

    if right_gap < left_gap:
        return idx, float(right_gap)

    return idx - 1, float(left_gap)


def original_frame_numbers(center_frame_num, window_size, frame_interval):
    half_window = window_size // 2
    return [
        center_frame_num + (i - half_window) * frame_interval
        for i in range(window_size)
    ]


def build_first_frame_index(frame_nums):
    out = {}
    for idx, frame_num in enumerate(frame_nums):
        key = int(frame_num)
        if key not in out:
            out[key] = idx
    return out


def period_ranges(periods):
    out = {}
    for period in np.unique(periods):
        idx = np.where(periods == period)[0]
        out[period] = (int(idx[0]), int(idx[-1]))
    return out


def nearest_index_in_values(values, target):
    idx = int(np.searchsorted(values, target))
    if idx <= 0:
        return 0
    if idx >= len(values):
        return len(values) - 1
    if abs(values[idx] - target) < abs(target - values[idx - 1]):
        return idx
    return idx - 1


def target_fps_indices(video_times, periods, center_idx, window_size, target_fps, same_period, ranges=None):
    center_time = video_times[center_idx]
    step = 1000.0 / target_fps
    half_window = window_size // 2

    if same_period:
        if ranges is None:
            ranges = period_ranges(periods)
        low, high = ranges[periods[center_idx]]
    else:
        low, high = 0, len(video_times) - 1

    subset = video_times[low:high + 1]
    indices = []

    for i in range(window_size):
        target_time = center_time + (i - half_window) * step
        local_idx = nearest_index_in_values(subset, target_time)
        indices.append(low + local_idx)

    return indices


def empty_tracking_row(frame_num):
    return pd.Series({
        "videoTimeMs": np.nan,
        "frameNum": frame_num,
        "period": -1,
        "balls": "[]",
        "homePlayers": "[]",
        "awayPlayers": "[]",
    })


def tracking_clip_original(tracking_df, first_frame_index, center_frame_num, window_size, frame_interval):
    frame_numbers = original_frame_numbers(center_frame_num, window_size, frame_interval)
    clip_rows = []

    for frame_num in frame_numbers:
        row_idx = first_frame_index.get(int(frame_num))
        if row_idx is not None:
            clip_rows.append(tracking_df.iloc[row_idx])
        else:
            clip_rows.append(empty_tracking_row(frame_num))

    return pd.DataFrame(clip_rows).reset_index(drop=True), frame_numbers


def tracking_clip_target_fps(tracking_df, indices):
    clip_df = tracking_df.iloc[indices].reset_index(drop=True)
    frame_numbers = [int(x) for x in clip_df["frameNum"].tolist()]
    return clip_df, frame_numbers


def video_frames_original(cap, position_ms, video_fps, window_size, frame_interval, img_size):
    import cv2

    center_frame = int((position_ms / 1000.0) * video_fps)
    start_frame = center_frame - (window_size // 2) * frame_interval
    frames = []

    for i in range(window_size):
        frame_idx = start_frame + i * frame_interval
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()

        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size, img_size))
            frames.append(frame)
        else:
            frames.append(np.zeros((img_size, img_size, 3), dtype=np.uint8))

    return np.array(frames)


def video_frames_by_frame_numbers(cap, frame_numbers, window_size, img_size):
    import cv2

    frames = []

    for frame_idx in frame_numbers:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()

        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size, img_size))
            frames.append(frame)
        else:
            frames.append(np.zeros((img_size, img_size, 3), dtype=np.uint8))

    while len(frames) < window_size:
        frames.append(np.zeros((img_size, img_size, 3), dtype=np.uint8))

    return np.array(frames[:window_size])


def make_inputs(modality, split, frames_filename, tracking_filename):
    if modality == "video":
        return [{"type": "frames_npy", "path": f"{split}/{frames_filename}"}]

    if modality == "tracking":
        return [{"type": "tracking_parquet", "path": f"{split}/{tracking_filename}"}]

    return [
        {"type": "frames_npy", "path": f"frames_npy/{split}/{frames_filename}"},
        {"type": "tracking_parquet", "path": f"tracking_parquet/{split}/{tracking_filename}"},
    ]


def output_dirs(output_dir, split, modality):
    if modality == "video":
        frames_out = os.path.join(output_dir, split)
        tracking_out = None
    elif modality == "tracking":
        frames_out = None
        tracking_out = os.path.join(output_dir, split)
    else:
        frames_out = os.path.join(output_dir, "frames_npy", split)
        tracking_out = os.path.join(output_dir, "tracking_parquet", split)

    if frames_out:
        os.makedirs(frames_out, exist_ok=True)
    if tracking_out:
        os.makedirs(tracking_out, exist_ok=True)

    return frames_out, tracking_out


def count_kept_events(task):
    df = sorted_tracking_table(task["tracking_path"], columns=["videoTimeMs", "frameNum"])
    times = df["videoTimeMs"].to_numpy(dtype="float64")

    count = 0
    skipped = 0

    for event in task["events"]:
        label = event.get("label")
        if label not in task["labels"]:
            continue

        _, gap = nearest_index_from_times(times, event["position_ms"])
        if gap > task["tolerance_ms"]:
            skipped += 1
            continue

        count += 1

    return {
        "task_index": task["task_index"],
        "count": count,
        "skipped": skipped,
    }


def process_game(task):
    import cv2

    split = task["split"]
    game_id = task["game_id"]
    tracking_df = sorted_tracking_table(task["tracking_path"])

    video_times = tracking_df["videoTimeMs"].to_numpy(dtype="float64")
    frame_nums = tracking_df["frameNum"].to_numpy()
    periods = tracking_df["period"].to_numpy() if "period" in tracking_df.columns else np.full(len(tracking_df), -1)
    first_frame_index = build_first_frame_index(frame_nums)
    ranges = period_ranges(periods) if task["sampling_mode"] == "target-fps" and task["same_period"] else None

    cap = None
    video_fps = None

    if task["modality"] in ("video", "both"):
        cap = cv2.VideoCapture(task["video_path"])
        video_fps = cap.get(cv2.CAP_PROP_FPS)

    data_entries = []
    local_idx = 0
    skipped = 0

    for event in task["events"]:
        label = event.get("label")
        if label not in task["labels"]:
            continue

        position_ms = event["position_ms"]
        center_idx, gap = nearest_index_from_times(video_times, position_ms)

        if gap > task["tolerance_ms"]:
            skipped += 1
            continue

        global_idx = task["start_idx"] + local_idx
        closest_row = tracking_df.iloc[center_idx]
        center_frame_num = int(closest_row["frameNum"])

        tracking_clip = None
        frame_numbers = None

        if task["sampling_mode"] == "original":
            if task["modality"] in ("tracking", "both"):
                tracking_clip, frame_numbers = tracking_clip_original(
                    tracking_df,
                    first_frame_index,
                    center_frame_num,
                    task["window_size"],
                    task["frame_interval"],
                )
            else:
                frame_numbers = original_frame_numbers(center_frame_num, task["window_size"], task["frame_interval"])
        else:
            indices = target_fps_indices(
                video_times,
                periods,
                center_idx,
                task["window_size"],
                task["target_fps"],
                task["same_period"],
                ranges,
            )
            frame_numbers = [int(x) for x in tracking_df.iloc[indices]["frameNum"].tolist()]

            if task["modality"] in ("tracking", "both"):
                tracking_clip, _ = tracking_clip_target_fps(tracking_df, indices)

        frames_filename = f"clip_{global_idx:06d}.npy"
        tracking_filename = f"clip_{global_idx:06d}.parquet"

        if task["modality"] in ("video", "both"):
            if task["sampling_mode"] == "original":
                frames = video_frames_original(
                    cap,
                    position_ms,
                    video_fps,
                    task["window_size"],
                    task["frame_interval"],
                    task["img_size"],
                )
            else:
                frames = video_frames_by_frame_numbers(
                    cap,
                    frame_numbers,
                    task["window_size"],
                    task["img_size"],
                )
            np.save(os.path.join(task["frames_out"], frames_filename), frames)

        if task["modality"] in ("tracking", "both"):
            tracking_clip.to_parquet(
                os.path.join(task["tracking_out"], tracking_filename),
                engine="pyarrow",
                compression=None,
                index=False,
            )

        data_entries.append({
            "id": f"{split}_{global_idx:06d}",
            "inputs": make_inputs(task["modality"], split, frames_filename, tracking_filename),
            "labels": {
                "action": {
                    "label": label,
                }
            },
            "metadata": {
                "game_id": game_id,
                "game_time": event.get("gameTime", ""),
                "position_ms": position_ms,
                "team": event.get("team", ""),
            },
        })

        local_idx += 1

    if cap is not None:
        cap.release()

    if skipped > 0:
        print(f"{split}/{game_id}: skipped {skipped} events with alignment gap > {task['tolerance_ms']} ms")

    return {
        "task_index": task["task_index"],
        "data": data_entries,
        "skipped": skipped,
    }


def run_parallel(fn, tasks, workers, desc):
    if workers > 1:
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(fn, task) for task in tasks]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=desc):
                results.append(future.result())
        return results

    return [fn(task) for task in tqdm(tasks, total=len(tasks), desc=desc)]


def write_annotations(split, entries, labels, args, counts):
    modalities = (
        ["frames_npy"] if args.modality == "video" else
        ["tracking_parquet"] if args.modality == "tracking" else
        ["frames_npy", "tracking_parquet"]
    )

    annotation = {
        "version": "2.0",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "task": "action_classification",
        "modalities": modalities,
        "dataset_name": f"{args.dataset_name}_{'multimodal' if args.modality == 'both' else args.modality}_{split}",
        "metadata": {
            "split": split,
            "source": args.source,
            "created_by": args.created_by,
            "modality": args.modality,
            "sampling_mode": args.sampling_mode,
            "window_size": args.window_size,
            "frame_interval": args.frame_interval,
            "target_fps": args.target_fps,
            "same_period": args.same_period,
            "tolerance_ms": args.tolerance_ms,
            "img_size": args.img_size,
        },
        "labels": {
            "action": {
                "type": "single_label",
                "labels": labels,
            }
        },
        "data": entries,
    }

    with open(os.path.join(args.output_dir, f"annotations_{split}.json"), "w") as f:
        json.dump(annotation, f, indent=2)

    print(f"{split}: {len(entries)} clips")
    for label in LABELS:
        print(f"  {label}: {counts.get(label, 0)}")


def build_tasks_for_split(split, entries, labels, args):
    frames_out, tracking_out = output_dirs(args.output_dir, split, args.modality)
    tasks = []

    for task_index, entry in enumerate(entries):
        game_id = entry["game_id"]
        events = sorted(entry["events"], key=lambda e: e["position_ms"])

        tracking_path = resolve_tracking_path(entry, args.spotting_dir, args.tracking_dir, split)
        if not os.path.exists(tracking_path):
            print(f"{split}/{game_id}: missing parquet, skipping")
            continue

        video_path = None
        if args.modality in ("video", "both"):
            video_path = resolve_video_path(entry, args.spotting_dir, args.video_dir, split)
            if not os.path.exists(video_path):
                print(f"{split}/{game_id}: missing mp4, skipping")
                continue

        tasks.append({
            "task_index": task_index,
            "modality": args.modality,
            "game_id": game_id,
            "split": split,
            "tracking_path": tracking_path,
            "video_path": video_path,
            "events": events,
            "labels": labels,
            "start_idx": None,
            "window_size": args.window_size,
            "frame_interval": args.frame_interval,
            "target_fps": args.target_fps,
            "img_size": args.img_size,
            "tolerance_ms": args.tolerance_ms,
            "sampling_mode": args.sampling_mode,
            "same_period": args.same_period,
            "frames_out": frames_out,
            "tracking_out": tracking_out,
        })

    return tasks


def assign_start_indices(tasks, count_results):
    counts_by_task = {r["task_index"]: r["count"] for r in count_results}
    skipped_by_task = {r["task_index"]: r["skipped"] for r in count_results}

    start = 0
    assigned = []

    for task in sorted(tasks, key=lambda t: t["task_index"]):
        count = counts_by_task.get(task["task_index"], 0)
        task = dict(task)
        task["start_idx"] = start
        task["expected_count"] = count
        task["expected_skipped"] = skipped_by_task.get(task["task_index"], 0)
        assigned.append(task)
        start += count

    return assigned, start


def parse_args():
    parser = argparse.ArgumentParser(description="Create GAR/action-classification clips from action spotting annotations")
    parser.add_argument("--modality", choices=["tracking", "video", "both"], default="both")
    parser.add_argument("--spotting-dir", required=True)
    parser.add_argument("--tracking-dir", default=None)
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--frame-interval", type=int, default=9)
    parser.add_argument("--target-fps", type=float, default=3.33)
    parser.add_argument("--sampling-mode", choices=["original", "target-fps"], default="original")
    parser.add_argument("--same-period", action="store_true")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--tolerance-ms", type=float, default=10.0)
    parser.add_argument("--source", default="PFF-FC")
    parser.add_argument("--created-by", default="Drishya Karki")
    parser.add_argument("--dataset-name", default="soccernet_gar")
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    parser.add_argument("--num-workers", type=int, default=max(1, mp.cpu_count() - 2))
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for split in args.splits:
        entries, labels = load_spotting_split(args.spotting_dir, split)
        tasks = build_tasks_for_split(split, entries, labels, args)

        print(f"{split}: checking alignment for {len(tasks)} games")
        count_results = run_parallel(count_kept_events, tasks, args.num_workers, f"{split} alignment")
        tasks, planned = assign_start_indices(tasks, count_results)

        print(
            f"{split}: cutting {planned} clips from {len(tasks)} games "
            f"with modality={args.modality}, sampling_mode={args.sampling_mode}"
        )

        game_results = run_parallel(process_game, tasks, args.num_workers, f"{split} clips")
        ordered_results = sorted(game_results, key=lambda r: r["task_index"])
        data_entries = [entry for result in ordered_results for entry in result["data"]]
        data_entries.sort(key=lambda d: d["id"])

        counts = defaultdict(int)
        for entry in data_entries:
            counts[entry["labels"]["action"]["label"]] += 1

        write_annotations(split, data_entries, labels, args, counts)


if __name__ == "__main__":
    main()
    