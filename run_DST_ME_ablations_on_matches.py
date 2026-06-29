import argparse
import numpy as np
import math
import os
import h5py
import json
import torch

from models.model_DST_MultiEntity import DST_Logits2Events


def parse_args():
    p = argparse.ArgumentParser(description="Run Multi-Entity DST inference on matches")

    default_data_root = os.getcwd()

    p.add_argument("--model_checkpoint", type=str, default="checkpoints/best_model.pt",
                   help="Filename of the checkpoint")
    p.add_argument("--data_root", type=str, default=default_data_root,
                   help="Root folder with data/")
    p.add_argument("--set_to_run", type=str, default="val",
                   help="Part of the dataset: train, val, challenge")
    p.add_argument("--run_name", type=str, default="DST_MultiEntity",
                   help="Run folder name under runs/")

    p.add_argument("--framespan", type=int, default=750)
    p.add_argument("--player_dim", type=int, default=22,
                   help="Per-player feature dim: 13 teamvec + 9 logits")
    p.add_argument("--outputdim", type=int, default=37)
    p.add_argument("--hiddendim", type=int, default=512)
    p.add_argument("--n_factorized_blocks", type=int, default=2)
    p.add_argument("--n_global_refine", type=int, default=1)
    p.add_argument("--n_dec_layers", type=int, default=6)
    p.add_argument("--numheads", type=int, default=8)
    p.add_argument("--use_spatial_attn", type=int, default=1)
    p.add_argument("--use_role_embed", type=int, default=1)

    return p.parse_args()


def build_teamvector_per_player(datah5, logits, player_dim=22):
    """
    Build per-player structured features for the multi-entity model.

    player_dim=22 → 8 upgraded features (N_NEW=8)
    player_dim=17 → 3 original features (N_NEW=3)

    Returns:
        player_features: (T, 26, player_dim) numpy array
        frame_range: (T,) numpy array of absolute frame numbers
    """
    N_NEW = player_dim - 14  # 5 raw + 9 logits = 14, rest = engineered
    FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, \
        X_POS, Y_POS, X_SPEED, Y_SPEED, \
        ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14)

    # ── Frame range ──────────────────────────────────────────
    data_min = int(datah5[:, FRAME].min())
    data_max = int(datah5[:, FRAME].max())
    logits_T = int(logits.shape[2])

    frame_range = np.arange(data_min, min(data_max, logits_T), dtype=np.int32)

    datah5 = datah5[(datah5[:, FRAME] >= frame_range[0]) & (datah5[:, FRAME] <= frame_range[-1])]
    logits = logits[:, :, frame_range[0]:(frame_range[-1] + 1)]

    # ── Build teamvec ────────────────────────────────────────
    T = len(frame_range)
    M = 26

    frame_raw = datah5[:, FRAME].astype(np.int32)
    frame0 = frame_range[0]
    frame_idx = frame_raw - frame0

    role_idx = datah5[:, ROLE_ID].astype(np.int32) - 1
    slot_idx = datah5[:, LEFT_TO_RIGHT].astype(np.int32) * 13 + role_idx

    msk = ((frame_idx >= 0) & (frame_idx < T) &
           (role_idx >= 0) & (role_idx < 13) &
           (slot_idx >= 0) & (slot_idx < M))

    x = datah5[msk, X_POS].astype(np.float32)
    y = datah5[msk, Y_POS].astype(np.float32)
    vx = datah5[msk, X_SPEED].astype(np.float32)
    vy = datah5[msk, Y_SPEED].astype(np.float32)
    roi_x = datah5[msk, ROI_X]
    obs = (~np.isnan(roi_x)).astype(np.float32)
    fi = frame_idx[msk]
    si = slot_idx[msk]

    teamvec = np.full((5, M, T), -15.0, dtype=np.float32)
    teamvec[0, si, fi] = x
    teamvec[1, si, fi] = y
    teamvec[2, si, fi] = vx
    teamvec[3, si, fi] = vy
    teamvec[4, si, fi] = obs

    # ── Geometric feature engineering (3 or 8 dims depending on player_dim) ──
    T_len = teamvec.shape[2]
    new_features = np.full((N_NEW, M, T_len), -1.0, dtype=np.float32)
    obs_mask = teamvec[4] == 1.0

    # 0. Speed (common)
    new_features[0][obs_mask] = np.sqrt(teamvec[2][obs_mask]**2 + teamvec[3][obs_mask]**2)

    # 1 & 2. Nearest teammate/opponent distance (common)
    pressure_radius = 0.05
    for t in range(T_len):
        t0_mask = obs_mask[0:13, t]; t1_mask = obs_mask[13:26, t]
        t0_x_valid = teamvec[0,0:13,t][t0_mask]; t0_y_valid = teamvec[1,0:13,t][t0_mask]
        t1_x_valid = teamvec[0,13:26,t][t1_mask]; t1_y_valid = teamvec[1,13:26,t][t1_mask]
        for m in range(M):
            if not obs_mask[m,t]: continue
            px, py = teamvec[0,m,t], teamvec[1,m,t]; is_team0 = (m < 13)
            tm_x = t0_x_valid if is_team0 else t1_x_valid
            tm_y = t0_y_valid if is_team0 else t1_y_valid
            opp_x = t1_x_valid if is_team0 else t0_x_valid
            opp_y = t1_y_valid if is_team0 else t0_y_valid
            if len(tm_x) > 1:
                dists = np.sqrt((tm_x-px)**2+(tm_y-py)**2); dists = dists[dists>0.01]
                if len(dists) > 0: new_features[1,m,t] = np.min(dists)
            if len(opp_x) > 0:
                dists = np.sqrt((opp_x-px)**2+(opp_y-py)**2)
                if len(dists) > 0:
                    new_features[2,m,t] = np.min(dists)
                    if N_NEW >= 8:
                        new_features[7,m,t] = np.sum(dists < pressure_radius) / 10.0

    if N_NEW >= 4:
        # 3. Acceleration scalar
        ax = np.zeros((M,T_len), dtype=np.float32); ay = np.zeros((M,T_len), dtype=np.float32)
        for m in range(M):
            visible = np.where(obs_mask[m])[0]
            if len(visible) >= 3:
                ax[m,visible] = np.gradient(teamvec[2,m,visible])
                ay[m,visible] = np.gradient(teamvec[3,m,visible])
        acc = np.sqrt(ax**2+ay**2); acc[~obs_mask] = -1.0
        new_features[3][obs_mask] = acc[obs_mask]
    if N_NEW >= 7:
        # 4-6. Goal distance + angle
        dx_to_goal = np.full((M,T_len), -1.0, dtype=np.float32)
        dx_to_goal[0:13] = 1.0 - teamvec[0,0:13]; dx_to_goal[13:26] = -teamvec[0,13:26]
        dy_to_goal = 0.5 - teamvec[1]
        goal_dist = np.sqrt(dx_to_goal**2+dy_to_goal**2); goal_dist[~obs_mask] = -1.0
        new_features[4][obs_mask] = goal_dist[obs_mask]
        goal_angle = np.arctan2(dy_to_goal, dx_to_goal)
        new_features[5][obs_mask] = np.cos(goal_angle)[obs_mask]
        new_features[6][obs_mask] = np.sin(goal_angle)[obs_mask]

    teamvec = np.concatenate([teamvec, new_features], axis=0)  # (5+N_NEW, 26, T)

    # ── Build per-player structured input ─────────────────────
    # teamvec: (13, 26, T) → (T, 26, 13)
    teamvec_pp = np.ascontiguousarray(np.transpose(teamvec, (2, 1, 0)))
    # logits: (9, 26, T) → (T, 26, 9)
    logits_pp = np.ascontiguousarray(np.transpose(logits, (2, 1, 0)))
    # Per-player features: (T, 26, 13+9) = (T, 26, 22)
    player_features = np.concatenate([teamvec_pp, logits_pp], axis=-1)

    return player_features, frame_range


if __name__ == '__main__':
    args = parse_args()

    DATA_ROOT = args.data_root
    RUN_NAME = args.run_name
    MODEL_CHECKPOINT = os.path.join(DATA_ROOT, "runs", RUN_NAME, args.model_checkpoint)
    SET_STATUS = args.set_to_run

    FRAMESPAN = args.framespan
    PLAYER_DIM = args.player_dim
    OUTPUT_DIM = args.outputdim
    HIDDEN_DIM = args.hiddendim
    N_FACTORIZED_BLOCKS = args.n_factorized_blocks
    N_GLOBAL_REFINE = args.n_global_refine
    N_DEC_LAYERS = args.n_dec_layers
    NUM_HEADS = args.numheads
    DROPOUT = 0.1

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Checkpoint: {MODEL_CHECKPOINT}")

    # ══════════════════════════════════════════════════════════
    # INSTANTIATE MODEL (Multi-Entity version)
    # ══════════════════════════════════════════════════════════
    model = DST_Logits2Events(
        framespan=FRAMESPAN,
        player_dim=PLAYER_DIM,
        output_dim=OUTPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        n_heads=NUM_HEADS,
        n_factorized_blocks=N_FACTORIZED_BLOCKS,
        n_dec_layers=N_DEC_LAYERS,
        dropout=DROPOUT,
        n_global_refine=N_GLOBAL_REFINE,
    )

    ckpt = torch.load(MODEL_CHECKPOINT, map_location=torch.device('cpu'))
    state_dict = ckpt['model_state_dict']
    model.load_state_dict(state_dict, strict=True)

    model = model.to(device)
    model.eval()
    print("[INFO] Model loaded successfully")

    # ══════════════════════════════════════════════════════════
    # INFERENCE ON FULL HALF-TIMES
    # ══════════════════════════════════════════════════════════
    logits_h5_path = os.path.join(DATA_ROOT, "TAAD_h5_Ensemble_Logits",
                                  f'preds_{SET_STATUS}.h5')
    data_h5_path = os.path.join(DATA_ROOT, "data",
                                f'{SET_STATUS}_tactical_data.h5')

    FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, \
        X_POS, Y_POS, X_SPEED, Y_SPEED, \
        ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14)
    PLAYERS_PER_TEAM = 13
    M = 26

    with h5py.File(data_h5_path, 'r') as data_h5_file:
        all_keys = list(data_h5_file.keys())

    all_events = {"keys": [], "events": {}}

    for k_idx, k in enumerate(all_keys):
        print(f"[{k_idx+1}/{len(all_keys)}] Processing {k} ...")

        with h5py.File(data_h5_path, 'r') as data_h5_file, \
             h5py.File(logits_h5_path, 'r') as logits_h5_file:
            datah5 = data_h5_file[k][:].astype(np.float64)
            logits = logits_h5_file[k][:].astype(np.float32)

        # Build per-player features
        player_features, frame_range = build_teamvector_per_player(datah5, logits, player_dim=args.player_dim)
        # player_features: (T_total, 26, 22)

        T_total = player_features.shape[0]
        start_frame, end_frame = int(frame_range[0]), int(frame_range[-1])

        # ── Pad to multiple of FRAMESPAN ─────────────────────
        pad_length = FRAMESPAN * math.ceil(T_total / FRAMESPAN) - T_total
        if pad_length > 0:
            player_features = np.concatenate(
                [player_features, np.zeros((pad_length, M, PLAYER_DIM), dtype=np.float32)],
                axis=0,
            )

        # ── Segment into windows ─────────────────────────────
        N_seg = player_features.shape[0] // FRAMESPAN
        player_features = player_features.reshape(N_seg, FRAMESPAN, M, PLAYER_DIM)

        # Build frame numbers per segment
        seg_frame_numbers = frame_range[:T_total]
        if pad_length > 0:
            seg_frame_numbers = np.concatenate(
                [seg_frame_numbers, np.full(pad_length, -1, dtype=np.int32)]
            )
        seg_frame_numbers = seg_frame_numbers.reshape(N_seg, FRAMESPAN)
        init_frames = seg_frame_numbers[:, 0].copy()  # (N_seg,)
        seg_frame_numbers = seg_frame_numbers - (init_frames[:, None] - 1)
        seg_frame_numbers[seg_frame_numbers < 0] = -1

        # ── Prepare tensors ──────────────────────────────────
        src = torch.from_numpy(player_features)              # (N_seg, 750, 26, 22)
        src_frames = torch.from_numpy(seg_frame_numbers)    # (N_seg, 750)
        src_key_padding_mask = (src_frames == -1)           # (N_seg, 750)

        # ── Run autoregressive inference ─────────────────────
        with torch.no_grad():
            action_probs, roleid_probs, frame_probs = model.forward_autoregressive(
                src=src.to(device),
                src_frames=src_frames.to(device),
                src_key_padding_mask=src_key_padding_mask.to(device),
                max_tgt_len=25,
            )

        action_preds = action_probs.argmax(-1).cpu().numpy()
        score_preds  = action_probs.max(-1)[0].cpu().numpy()
        roleid_preds = roleid_probs.argmax(-1).cpu().numpy()
        frame_preds  = frame_probs.argmax(-1).cpu().numpy()
        offset_frames_preds = frame_preds + init_frames[:, None]  # restore absolute frame

        B = action_preds.shape[0]

        raw_events = []
        for b in range(B):
            if (frame_preds[b].sum() == 0) or ((action_preds[b] == 9).sum() == 0):
                continue

            for t in range(25):
                curr_action = int(action_preds[b, t])
                curr_score = float(score_preds[b, t])

                if curr_action in (8, 9):
                    break

                roleid = int(roleid_preds[b, t])
                frame = int(offset_frames_preds[b, t])

                if (roleid != 26) and (start_frame <= frame <= end_frame):
                    cls_id = curr_action + 1
                    raw_events.append([frame, roleid, cls_id, curr_score])

        # ── Map role_id to jersey number ─────────────────────
        T_pred = T_total
        shirt_by_time = np.full((M, T_pred), -1, dtype=int)

        mask_sn = ~np.isnan(datah5[:, SHIRT_NUMBER])
        if np.any(mask_sn):
            frs_abs = datah5[mask_sn, FRAME].astype(int)
            ltrs = datah5[mask_sn, LEFT_TO_RIGHT].astype(int)
            rids = datah5[mask_sn, ROLE_ID].astype(int)
            shirts = datah5[mask_sn, SHIRT_NUMBER].astype(int)

            frs_rel = frs_abs - start_frame
            valid = ((frs_rel >= 0) & (frs_rel < T_pred) &
                     (rids >= 1) & (rids <= PLAYERS_PER_TEAM))
            frs_rel = frs_rel[valid]
            ltrs = ltrs[valid]
            rids = rids[valid]
            shirts = shirts[valid]

            m_idxs = ltrs * PLAYERS_PER_TEAM + (rids - 1)
            for m_idx, fr_rel, sn in zip(m_idxs, frs_rel, shirts):
                shirt_by_time[m_idx, fr_rel] = sn

        # Forward-fill then backward-fill missing jersey numbers
        for m_idx in range(M):
            last = -1
            for tt in range(T_pred):
                if shirt_by_time[m_idx, tt] == -1:
                    shirt_by_time[m_idx, tt] = last
                else:
                    last = shirt_by_time[m_idx, tt]
        for m_idx in range(M):
            nxt = -1
            for tt in range(T_pred - 1, -1, -1):
                if shirt_by_time[m_idx, tt] == -1:
                    shirt_by_time[m_idx, tt] = nxt
                else:
                    nxt = shirt_by_time[m_idx, tt]

        # ── Build final events ───────────────────────────────
        events = []
        for t_det_abs, m_idx, c_id, s in raw_events:
            t_rel = t_det_abs - start_frame
            if not (0 <= t_rel < T_pred):
                continue
            team_left_right = m_idx // PLAYERS_PER_TEAM
            shirt_number = int(shirt_by_time[m_idx, t_rel])
            events.append([int(t_det_abs), int(team_left_right),
                           int(shirt_number), int(c_id), float(s)])

        all_events["keys"].append(k)
        all_events["events"][k] = events

    # ══════════════════════════════════════════════════════════
    # SAVE
    # ══════════════════════════════════════════════════════════
    out_path = os.path.join(DATA_ROOT, "playbyplay_PRED")
    os.makedirs(out_path, exist_ok=True)
    out_path = os.path.join(out_path,
                            f'playbyplay_DST_ME_{SET_STATUS}_3dim.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_events, f, ensure_ascii=False, indent=2)

    total_events = sum(len(v) for v in all_events["events"].values())
    print(f"\nSaved {len(all_events['keys'])} games, total events = {total_events}")
    print(f"JSON written to: {out_path}")
