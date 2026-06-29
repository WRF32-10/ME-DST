import argparse
import gc
import os
from datetime import datetime

import cv2
import h5py
import numpy as np
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

from models.model_GNN import TAAD_GNN
from utils.utils_GNN import create_batched_graphs


def parse_args():
    p = argparse.ArgumentParser(
        description="Run TAAD-GNN on full matches/halves and store per-role logits"
    )

    default_data_root = os.getcwd()
    default_prediction_save_path = os.path.join(default_data_root, "GNN_predictions")

    p.add_argument("--model_checkpoint", type=str, default="checkpoints/best_model.pt", help="Filename of the checkpoint")
    p.add_argument("--data_root", type=str, default=default_data_root)
    p.add_argument("--save_path", type=str, default=default_prediction_save_path)
    p.add_argument(
        "--set_to_run",
        type=str,
        default="val",
        help="Dataset split to run: train, val, challenge",
    )
    p.add_argument("--start_index", type=int, default=0)
    p.add_argument(
        "--end_index",
        type=int,
        default=None,
        help="Exclusive end index in the HDF5 key list. Defaults to all remaining halves.",
    )
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--clip_length", type=int, default=50)
    p.add_argument(
        "--NSurrPlayers",
        type=int,
        default=3,
        help="Number of surrounding players used when building graph edges.",
    )
    p.add_argument(
        "--empty_cache_every",
        type=int,
        default=1,
        help="Release Python/CUDA cache every N inference windows. 0 disables it.",
    )

    return p.parse_args()


def resolve_checkpoint(data_root, checkpoint_arg):
    """Resolve both normal POSIX paths and legacy backslash checkpoint names."""
    if os.path.isabs(checkpoint_arg) and os.path.exists(checkpoint_arg):
        return checkpoint_arg

    run_root = os.path.join(data_root, "runs", "GNN_Baseline")

    candidates = [
        os.path.join(run_root, checkpoint_arg),
        os.path.join(run_root, checkpoint_arg.replace("\\", os.sep)),
        os.path.join(run_root, checkpoint_arg.replace("/", "\\")),
        os.path.join(data_root, checkpoint_arg),
        os.path.join(data_root, checkpoint_arg.replace("\\", os.sep)),
    ]

    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            return path

    # Return the most natural candidate so the later error message is informative.
    return candidates[0]


_VIDEO_READER_CACHE = {}


def get_clip(vidfilename, kept_frame_range, norm_mean=0.45, norm_std=0.225):
    """Load and normalize a frame sequence as (L, 352, 640, 3)."""
    if vidfilename not in _VIDEO_READER_CACHE:
        _VIDEO_READER_CACHE[vidfilename] = VideoReader(vidfilename, ctx=cpu(0))
    vr = _VIDEO_READER_CACHE[vidfilename]
    frames = vr.get_batch(np.asarray(kept_frame_range, dtype=np.int64)).asnumpy()
    h, w, _ = frames[0].shape

    if w != 640 or h != 352:
        resized = [
            cv2.resize(frame, (640, 352), interpolation=cv2.INTER_AREA)
            for frame in frames
        ]
        clip = np.stack(resized, axis=0)
    else:
        clip = frames

    if clip.size == 0:
        raise RuntimeError(f"get_clip failed for {vidfilename}")

    clip = clip.astype(np.float32) / 255.0
    clip = (clip - norm_mean) / norm_std
    return clip


def get_roi_masks_graphs(data, local_range, clip_length):
    """
    Build ROI, visibility mask and graph node tensor for one contiguous frame range.

    Returns
    -------
    rois:   (26, L, 5), with local frame index in column 0
    masks:  (26, L)
    graphs: (26, L, 6), [left_to_right, shirt_number, x, y, vx, vy]
    """
    (
        FRAME,
        PLAYER_ID,
        LEFT_TO_RIGHT,
        SHIRT_NUMBER,
        ROLE_ID,
        X_POS,
        Y_POS,
        X_SPEED,
        Y_SPEED,
        ROI_X,
        ROI_Y,
        ROI_WIDTH,
        ROI_HEIGHT,
        CLS,
    ) = range(14)

    roles_list = list(range(1, 14))
    coeff = 1.125

    all_rois = []
    all_masks = []
    all_graphdata = []

    for left_to_right in [0, 1]:
        for role_id in roles_list:
            localdata = data[
                (data[:, LEFT_TO_RIGHT] == left_to_right)
                & (data[:, ROLE_ID] == role_id)
            ].copy()

            tracklet_roi = []
            tracklet_mask = []
            node_data = np.full((clip_length, 6), -15.0, dtype=np.float32)

            if localdata.size != 0:
                ld = localdata[np.argsort(localdata[:, FRAME])]
                frames_abs = ld[:, FRAME].astype(np.int64)
                start = int(local_range[0])
                end = int(local_range[-1])
                in_range = (frames_abs >= start) & (frames_abs <= end)
                frames_abs = frames_abs[in_range]
                vals = ld[in_range][
                    :,
                    [
                        LEFT_TO_RIGHT,
                        SHIRT_NUMBER,
                        X_POS,
                        Y_POS,
                        X_SPEED,
                        Y_SPEED,
                    ],
                ].astype(np.float32)
                vals = np.nan_to_num(vals, nan=-15.0)
                frames_local = frames_abs - start

                for f_loc, v in zip(frames_local, vals):
                    if 0 <= f_loc < clip_length:
                        node_data[f_loc] = v

            for tidx, frame_abs in enumerate(local_range):
                bbox = (
                    localdata[
                        (localdata[:, FRAME] == frame_abs)
                        & (~np.isnan(localdata[:, ROI_X]))
                    ]
                    if len(localdata) > 0
                    else []
                )

                if len(bbox) > 0:
                    tlx = int(
                        max(
                            min(
                                1920,
                                int(
                                    bbox[0, ROI_X]
                                    - ((coeff - 1.0) * bbox[0, ROI_WIDTH] // 2)
                                ),
                            ),
                            0,
                        )
                        / 3
                    )
                    tly = int(
                        max(
                            min(
                                1080,
                                int(
                                    bbox[0, ROI_Y]
                                    - ((coeff - 1.0) * bbox[0, ROI_HEIGHT] // 2)
                                ),
                            ),
                            0,
                        )
                        / 3.068181
                    )
                    brx = int(
                        max(
                            min(
                                1920,
                                int(bbox[0, ROI_X] + (coeff * bbox[0, ROI_WIDTH])),
                            ),
                            0,
                        )
                        / 3
                    )
                    bry = int(
                        max(
                            min(
                                1080,
                                int(bbox[0, ROI_Y] + (coeff * bbox[0, ROI_HEIGHT])),
                            ),
                            0,
                        )
                        / 3.068181
                    )

                    tlx = max(0, min(639, tlx))
                    tly = max(0, min(351, tly))
                    brx = max(0, min(640, brx))
                    bry = max(0, min(352, bry))

                    if (brx - tlx) < 2 or (bry - tly) < 2:
                        tracklet_roi.append(np.array([tidx, 100, 100, 200, 200]))
                        tracklet_mask.append(0.0)
                    else:
                        tracklet_roi.append(np.array([tidx, tlx, tly, brx, bry]))
                        tracklet_mask.append(1.0)
                else:
                    tracklet_roi.append(np.array([tidx, 100, 100, 200, 200]))
                    tracklet_mask.append(0.0)

            all_rois.append(np.stack(tracklet_roi, axis=0))
            all_masks.append(np.asarray(tracklet_mask, dtype=np.float32))
            all_graphdata.append(node_data)

    rois = np.stack(all_rois, axis=0).astype(np.float32)
    masks = np.stack(all_masks, axis=0).astype(np.float32)
    graphs = np.stack(all_graphdata, axis=0).astype(np.float32)

    return rois, masks, graphs


def _prepare_batch_tensors(
    clip_np,
    rois_np,
    masks_np,
    graphs_np,
    batch_size,
    clip_length,
    device,
):
    """Convert continuous B*T arrays to model-ready tensors."""
    total_len, height, width, _ = clip_np.shape
    target_len = batch_size * clip_length

    if total_len < target_len:
        pad_clip = np.zeros((target_len, height, width, 3), dtype=np.float32)
        pad_clip[:total_len] = clip_np
        clip_np = pad_clip

    clip = torch.from_numpy(clip_np).float()
    clip = clip.reshape(batch_size, clip_length, height, width, 3)
    clip = clip.permute(0, 4, 1, 2, 3).to(device, non_blocking=True)
    if device.type == "cuda":
        clip = clip.half()

    # rois_np / masks_np / graphs_np are (M, B*T, ...)
    rois = rois_np.reshape(26, batch_size, clip_length, 5)
    rois[:, :, :, 0] = rois[:, :, :, 0] - rois[:, :, :1, 0]
    rois = torch.from_numpy(rois).float().permute(1, 0, 2, 3)
    rois = rois.to(device, non_blocking=True)

    masks = masks_np.reshape(26, batch_size, clip_length)
    masks = torch.from_numpy(masks).float().permute(1, 0, 2)
    masks = masks.to(device, non_blocking=True)

    graphs = graphs_np.reshape(26, batch_size, clip_length, 6)
    graphs = torch.from_numpy(graphs).float().permute(1, 0, 2, 3)

    return clip, rois, masks, graphs


def run_window_batch(
    model,
    data,
    vidfile,
    local_range,
    batch_size,
    clip_length,
    n_surrounding_players,
    device,
):
    """Run one B*T frame block and return logits as (9, 26, B*T)."""
    actual_len = len(local_range)
    target_len = batch_size * clip_length

    clip_np = get_clip(vidfile, local_range)

    if actual_len < target_len:
        padded_range = list(range(local_range[0], local_range[0] + target_len))
    else:
        padded_range = local_range

    rois_np, masks_np, graphs_np = get_roi_masks_graphs(
        data=data,
        local_range=padded_range,
        clip_length=target_len,
    )

    clip, rois, masks, graphs = _prepare_batch_tensors(
        clip_np=clip_np,
        rois_np=rois_np,
        masks_np=masks_np,
        graphs_np=graphs_np,
        batch_size=batch_size,
        clip_length=clip_length,
        device=device,
    )

    graph_data = create_batched_graphs(graphs.float(), n_surrounding_players)
    if device.type == "cpu":
        graph_data.x = graph_data.x.float()
        if getattr(graph_data, "edge_attr", None) is not None:
            graph_data.edge_attr = graph_data.edge_attr.float()
    graph_data = graph_data.to(device, non_blocking=True)

    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = model([clip, rois, masks, graph_data])
        else:
            pred = model([clip, rois, masks, graph_data])

    logits = pred.permute(1, 2, 0, 3).reshape(9, 26, -1)
    logits_np = logits.detach().cpu().numpy().astype(np.float16)

    del clip, rois, masks, graphs, graph_data, pred, logits
    return logits_np


def extract_logits(
    model,
    game_idx_h,
    video_path,
    data_path,
    save_path,
    batch_size,
    clip_length,
    n_surrounding_players,
    device,
    empty_cache_every=1,
):
    M = 26
    T = clip_length

    (
        FRAME,
        PLAYER_ID,
        LEFT_TO_RIGHT,
        SHIRT_NUMBER,
        ROLE_ID,
        X_POS,
        Y_POS,
        X_SPEED,
        Y_SPEED,
        ROI_X,
        ROI_Y,
        ROI_WIDTH,
        ROI_HEIGHT,
        CLS,
    ) = range(14)

    game_idx = game_idx_h.split("_")[1]
    vidfile = os.path.join(video_path, f"game_{game_idx}.mp4")

    with h5py.File(data_path, "r") as h5_file:
        data = h5_file[game_idx_h][:].astype(np.float64)

    observable = data[~np.isnan(data[:, ROI_X].astype(np.float64))]
    if observable.size == 0:
        print(f"[WARN] No observable frames for {game_idx_h}; skipped.")
        return 0

    total_frame_range = np.sort(np.unique(observable[:, FRAME]))
    minf = int(total_frame_range.min())
    maxf = int(total_frame_range.max())

    batch_span = T * batch_size

    def run_pass(start_minf):
        batch_frames = list(np.arange(start_minf, maxf + 1, batch_span))
        if len(batch_frames) == 0 or batch_frames[0] != start_minf:
            batch_frames.insert(0, start_minf)
        if batch_frames[-1] < maxf:
            batch_frames.append(maxf)

        start_frames = batch_frames[:-1]
        end_frames = batch_frames[1:]

        pass_logits = []
        window_pairs = list(zip(start_frames, end_frames))
        for win_idx, (sf, ef) in enumerate(tqdm(
            window_pairs,
            desc=f"{game_idx_h} windows",
            leave=False,
        )):
            local_range = list(range(int(sf), int(ef)))
            if len(local_range) == 0:
                continue
            logits = run_window_batch(
                model=model,
                data=data,
                vidfile=vidfile,
                local_range=local_range,
                batch_size=batch_size,
                clip_length=clip_length,
                n_surrounding_players=n_surrounding_players,
                device=device,
            )
            pass_logits.append(logits)

            if empty_cache_every and (win_idx + 1) % empty_cache_every == 0:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if not pass_logits:
            return np.zeros((9, M, 0), dtype=np.float16)

        return np.concatenate(pass_logits, axis=-1)

    # First pass: regular non-overlapping windows.
    all_logits = run_pass(minf)
    _, _, length = all_logits.shape

    avg_logits = np.zeros((9, M, minf + length), dtype=np.float16)
    avg_logits[:, :, minf : (minf + length)] = all_logits

    # Second pass: shifted by half a window, averaged over the overlap.
    shift = T // 2
    shifted_minf = minf + shift
    shifted_logits = run_pass(shifted_minf)
    _, _, shifted_length = shifted_logits.shape

    overlap = max(0, shifted_length - shift)
    if overlap > 0:
        target_start = shifted_minf
        target_end = shifted_minf + overlap
        if target_end > avg_logits.shape[-1]:
            pad = target_end - avg_logits.shape[-1]
            avg_logits = np.pad(avg_logits, ((0, 0), (0, 0), (0, pad)))
        avg_logits[:, :, target_start:target_end] = (
            shifted_logits[:, :, :overlap]
            + avg_logits[:, :, target_start:target_end]
        ) / 2

    out_file = os.path.join(save_path, f"avg_logits_{game_idx_h}.npy")
    with open(out_file, "wb") as f:
        np.save(f, avg_logits)

    return 1


if __name__ == "__main__":
    args = parse_args()

    data_root = args.data_root
    save_path = args.save_path
    set_status = args.set_to_run
    start_idx = args.start_index
    end_idx = args.end_index
    batch_size = args.batch_size
    clip_length = args.clip_length
    n_surrounding_players = args.NSurrPlayers

    os.makedirs(save_path, exist_ok=True)

    args_file = os.path.join(save_path, "run_config.txt")
    with open(args_file, "w", encoding="utf-8") as f:
        f.write("GNN inference configuration:\n")
        f.write(f"timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    checkpoint_path = resolve_checkpoint(data_root, args.model_checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "Checkpoint not found. Tried resolving from: "
            f"{args.model_checkpoint}. Final candidate: {checkpoint_path}"
        )
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")

    model = TAAD_GNN()
    ckpt = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    h5file_path = os.path.join(data_root, "data", f"{set_status}_tactical_data.h5")
    with h5py.File(h5file_path, "r") as f:
        list_halftimes = list(f.keys())

    selected_halftimes = list_halftimes[start_idx:end_idx]
    videopath = os.path.join(data_root, "videos")

    processed = []
    for game_idx_h in tqdm(selected_halftimes):
        result = extract_logits(
            model=model,
            game_idx_h=game_idx_h,
            video_path=videopath,
            data_path=h5file_path,
            save_path=save_path,
            batch_size=batch_size,
            clip_length=clip_length,
            n_surrounding_players=n_surrounding_players,
            device=device,
            empty_cache_every=args.empty_cache_every,
        )
        processed.append((game_idx_h, result))

    print(processed)
