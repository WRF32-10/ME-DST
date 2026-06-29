import argparse
import numpy as np
import math
import os
import h5py
import json
import torch

from models.model_DST_Baseline import DST_Logits2Events


def parse_args():
    p = argparse.ArgumentParser(description="Run ExpD inference — Flat Transformer + 8 features")

    default_data_root = os.getcwd()

    p.add_argument("--model_checkpoint", type=str, default="checkpoints/best_model.pt")
    p.add_argument("--data_root", type=str, default=default_data_root)
    p.add_argument("--set_to_run", type=str, default="val",
                   help="train, val, or challenge")
    p.add_argument("--run_name", type=str, default="DST_ExpD_Flat8Feat")

    p.add_argument("--framespan", type=int, default=750)
    p.add_argument("--inputdim", type=int, default=572,
                   help="338 teamvec + 234 logits = 572")
    p.add_argument("--outputdim", type=int, default=37)
    p.add_argument("--hiddendim", type=int, default=512)
    p.add_argument("--numlayers", type=int, default=6)
    p.add_argument("--numheads", type=int, default=8)

    return p.parse_args()


def build_teamvector_8feat(datah5, logits):
    """
    Build flat encoder input with 8 upgraded geometric features.

    Returns:
        EncoderData: (T, 573) tensor — frame_range column + teamvec(338) + logits(234)
    """
    FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, \
        X_POS, Y_POS, X_SPEED, Y_SPEED, \
        ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14)

    data_min = int(datah5[:, FRAME].min())
    data_max = int(datah5[:, FRAME].max())
    logits_T = int(logits.shape[2])

    frame_range = np.arange(data_min, min(data_max, logits_T), dtype=np.int32)

    datah5 = datah5[(datah5[:, FRAME] >= frame_range[0]) & (datah5[:, FRAME] <= frame_range[-1])]
    logits = logits[:, :, frame_range[0]:(frame_range[-1] + 1)]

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

    # ── 8 upgraded geometric features ─────────────────────────
    T_len = teamvec.shape[2]
    N_NEW = 8
    new_features = np.full((N_NEW, M, T_len), -1.0, dtype=np.float32)
    obs_mask = teamvec[4] == 1.0

    # 0. Speed
    new_features[0][obs_mask] = np.sqrt(
        teamvec[2][obs_mask]**2 + teamvec[3][obs_mask]**2
    )

    # 1 & 2. Nearest teammate/opponent distance  +  7. Pressure
    pressure_radius = 0.05
    for t in range(T_len):
        t0_mask = obs_mask[0:13, t]
        t1_mask = obs_mask[13:26, t]
        t0_x_valid = teamvec[0, 0:13, t][t0_mask]
        t0_y_valid = teamvec[1, 0:13, t][t0_mask]
        t1_x_valid = teamvec[0, 13:26, t][t1_mask]
        t1_y_valid = teamvec[1, 13:26, t][t1_mask]

        for m in range(M):
            if not obs_mask[m, t]:
                continue
            px, py = teamvec[0, m, t], teamvec[1, m, t]
            is_team0 = (m < 13)

            tm_x = t0_x_valid if is_team0 else t1_x_valid
            tm_y = t0_y_valid if is_team0 else t1_y_valid
            opp_x = t1_x_valid if is_team0 else t0_x_valid
            opp_y = t1_y_valid if is_team0 else t0_y_valid

            if len(tm_x) > 1:
                dists = np.sqrt((tm_x - px)**2 + (tm_y - py)**2)
                dists = dists[dists > 0.01]
                if len(dists) > 0:
                    new_features[1, m, t] = np.min(dists)

            if len(opp_x) > 0:
                dists = np.sqrt((opp_x - px)**2 + (opp_y - py)**2)
                if len(dists) > 0:
                    new_features[2, m, t] = np.min(dists)
                    new_features[7, m, t] = np.sum(dists < pressure_radius) / 10.0

    # 3. Acceleration scalar
    ax = np.zeros((M, T_len), dtype=np.float32)
    ay = np.zeros((M, T_len), dtype=np.float32)
    for m in range(M):
        visible = np.where(obs_mask[m])[0]
        if len(visible) >= 3:
            ax[m, visible] = np.gradient(teamvec[2, m, visible])
            ay[m, visible] = np.gradient(teamvec[3, m, visible])
    acc = np.sqrt(ax**2 + ay**2)
    acc[~obs_mask] = -1.0
    new_features[3][obs_mask] = acc[obs_mask]

    # 4. Distance to attacking goal
    dx_to_goal = np.full((M, T_len), -1.0, dtype=np.float32)
    dx_to_goal[0:13] = 1.0 - teamvec[0, 0:13]
    dx_to_goal[13:26] = -teamvec[0, 13:26]
    dy_to_goal = 0.5 - teamvec[1]
    goal_dist = np.sqrt(dx_to_goal**2 + dy_to_goal**2)
    goal_dist[~obs_mask] = -1.0
    new_features[4][obs_mask] = goal_dist[obs_mask]

    # 5 & 6. Goal angle (cos + sin)
    goal_angle = np.arctan2(dy_to_goal, dx_to_goal)
    new_features[5][obs_mask] = np.cos(goal_angle)[obs_mask]
    new_features[6][obs_mask] = np.sin(goal_angle)[obs_mask]

    teamvec = np.concatenate([teamvec, new_features], axis=0)  # (13, 26, T)

    # ── Flatten to (T, teamvec_dim + logits_dim) ──────────────
    teamvec_flat = np.ascontiguousarray(
        np.transpose(teamvec, (2, 0, 1)).reshape(T, -1)
    )  # (T, 338)
    logits_flat = np.ascontiguousarray(
        np.transpose(logits, (2, 0, 1)).reshape(T, -1)
    )  # (T, 234)

    # 1 + 338 + 234 = 573
    EncoderData = torch.from_numpy(
        np.concatenate([frame_range[:, None], teamvec_flat, logits_flat], axis=1)
    )
    return EncoderData


def one_hot_encode_with_padding(framesnb, N):
    B, T = framesnb.shape
    one_hot = torch.zeros(B, T, N + 2, dtype=torch.float32)
    tensor = framesnb.long()
    valid_mask = (tensor >= 0) & (tensor <= N)
    one_hot[torch.arange(B).unsqueeze(1), torch.arange(T).unsqueeze(0), tensor] = valid_mask.float()
    padding_mask = tensor == -1
    one_hot[torch.arange(B).unsqueeze(1), torch.arange(T).unsqueeze(0),
            torch.full_like(tensor, N + 1)] = padding_mask.float()
    return one_hot


if __name__ == '__main__':
    args = parse_args()

    DATA_ROOT = args.data_root
    RUN_NAME = args.run_name
    MODEL_CHECKPOINT = os.path.join(DATA_ROOT, "runs", RUN_NAME, args.model_checkpoint)
    SET_STATUS = args.set_to_run

    FRAMESPAN = args.framespan
    INPUT_DIM = args.inputdim   # 572
    OUTPUT_DIM = args.outputdim
    HIDDEN_DIM = args.hiddendim
    NUM_LAYERS = args.numlayers
    NUM_HEADS = args.numheads
    DROPOUT = 0.1

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Checkpoint: {MODEL_CHECKPOINT}")

    # ══════════════════════════════════════════════════════════
    # MODEL — Flat Transformer (Baseline)
    # ══════════════════════════════════════════════════════════
    model = DST_Logits2Events(framespan=FRAMESPAN,
                              input_dim=INPUT_DIM,
                              output_dim=OUTPUT_DIM,
                              hidden_dim=HIDDEN_DIM,
                              n_heads=NUM_HEADS,
                              n_enc_layers=NUM_LAYERS,
                              n_dec_layers=NUM_LAYERS,
                              dropout=DROPOUT)

    ckpt = torch.load(MODEL_CHECKPOINT, map_location=torch.device('cpu'))
    state_dict = ckpt['model_state_dict']
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()
    print("[INFO] Model loaded")

    # ══════════════════════════════════════════════════════════
    # INFERENCE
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

        data = build_teamvector_8feat(datah5, logits)  # (T, 573)

        start_frame, end_frame = int(data[:, 0].min()), int(data[:, 0].max())
        T_total = data.shape[0]

        # ── Pad to multiple of FRAMESPAN ─────────────────────
        FEAT_DIM = 573
        pad_length = FRAMESPAN * math.ceil(T_total / FRAMESPAN) - T_total
        data = np.concatenate([data, np.zeros((pad_length, FEAT_DIM))], axis=0)
        data = data.reshape(-1, FRAMESPAN, FEAT_DIM)

        init_frames = data[:, 0, 0][:, None].copy()
        data[:, :, 0] -= (init_frames - 1)
        enc_abs_framenb = data[:, :, 0].copy()
        enc_abs_framenb[enc_abs_framenb < 0] = -1
        data = data[:, :, 1:].copy()  # drop frame column → (N, 750, 572)

        src = torch.from_numpy(data).float()
        enc_abs_framenb = torch.from_numpy(enc_abs_framenb)
        src_key_padding_mask = (enc_abs_framenb == -1)
        src = torch.cat([src, one_hot_encode_with_padding(enc_abs_framenb, FRAMESPAN)], dim=-1).float()

        with torch.no_grad():
            preds = model.forward_autoregressive(
                src=src.to(device),
                src_frames=enc_abs_framenb.to(device),
                src_key_padding_mask=src_key_padding_mask.to(device),
                max_tgt_len=25,
            )

        action_probs = preds[0]
        roleid_probs = preds[1]
        frame_probs = preds[2]

        action_preds = action_probs.argmax(-1).cpu().numpy()
        score_preds = action_probs.max(-1)[0].cpu().numpy()
        roleid_preds = roleid_probs.argmax(-1).cpu().numpy()
        frame_preds = frame_probs.argmax(-1).cpu().numpy()
        offset_frames_preds = frame_preds + init_frames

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

        # ── Map role_id → jersey number ─────────────────────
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
            frs_rel, ltrs, rids, shirts = \
                frs_rel[valid], ltrs[valid], rids[valid], shirts[valid]

            m_idxs = ltrs * PLAYERS_PER_TEAM + (rids - 1)
            for m_idx, fr_rel, sn in zip(m_idxs, frs_rel, shirts):
                shirt_by_time[m_idx, fr_rel] = sn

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
    out_path = os.path.join(out_path, f'playbyplay_DST_ExpD_{SET_STATUS}.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_events, f, ensure_ascii=False, indent=2)

    total_events = sum(len(v) for v in all_events["events"].values())
    print(f"\nSaved {len(all_events['keys'])} games, total events = {total_events}")
    print(f"JSON → {out_path}")
