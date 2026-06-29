import argparse
import numpy as np
import math
import os
import h5py
import json
import torch

from models.model_DST_abla_trans import DST_Logits2Events
def parse_args():

    p = argparse.ArgumentParser(description="run DST Baseline and store predictions")

    default_data_root = os.getcwd()

    p.add_argument("--model_checkpoint", type=str, default=r"checkpoints\best_model.pt", help="Filename of the checkpoint")
    p.add_argument("--data_root", type=str, default=default_data_root, help="Root folder with data/")
    p.add_argument("--set_to_run", type=str, default=r"val", help="Part of the dataset to run : train, val, challenge")

    p.add_argument("--framespan", type=int, default=750)
    # 【修改默认值】原版为364，特征工程后为 442
    p.add_argument("--inputdim", type=int, default=442)
    p.add_argument("--outputdim", type=int, default=37)
    p.add_argument("--hiddendim", type=int, default=512)
    p.add_argument("--numlayers", type=int, default=6)
    p.add_argument("--numheads", type=int, default=8)

    return p.parse_args()


if __name__ == '__main__':

    args = parse_args()

    DATA_ROOT = args.data_root
    MODEL_CHECKPOINT = args.model_checkpoint
    MODEL_CHECKPOINT = os.path.join(DATA_ROOT, "runs", "DST_Ensemble_trans_ver2", MODEL_CHECKPOINT)
    SET_STATUS = args.set_to_run
    FRAMESPAN = args.framespan
    INPUT_DIM = args.inputdim
    OUTPUT_DIM = args.outputdim
    HIDDEN_DIM = args.hiddendim
    NUM_LAYERS = args.numlayers
    NUM_HEADS = args.numheads
    DROPOUT = 0.1

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(device)


    def build_teamvector(data, logits):

        FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, X_POS, Y_POS, X_SPEED, Y_SPEED, ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14) 

        ##############################
        #### LOAD DATA AND LOGITS ####

        data_min = int(data[:, FRAME].min())
        data_max = int(data[:, FRAME].max())
        logits_T = int(logits.shape[2])

        frame_range = np.arange(data_min, min(data_max, logits_T), dtype=np.int32)

        data = data[(data[:,FRAME]>=frame_range[0])&(data[:,FRAME]<=frame_range[-1])]
        logits = logits[:,:,frame_range[0]:(frame_range[-1] + 1)] 

        ###########################
        #### BUILD TEAM VECTOR ####

        T = len(frame_range)
        M = 26

        frame_raw = data[:, FRAME].astype(np.int32)
        frame0 = frame_range[0]
        frame_idx = frame_raw - frame0

        role_idx = data[:, ROLE_ID].astype(np.int32) - 1
        slot_idx = data[:, LEFT_TO_RIGHT].astype(np.int32) * 13 + role_idx

        msk = ((frame_idx>=0)&(frame_idx<T)&(role_idx>=0)&(role_idx<13)&(slot_idx>=0)&(slot_idx<M))

        x = data[msk, X_POS].astype(np.float32)
        y = data[msk, Y_POS].astype(np.float32)
        vx = data[msk, X_SPEED].astype(np.float32)
        vy = data[msk, Y_SPEED].astype(np.float32)
        roi_x = data[msk, ROI_X]
        obs = (~np.isnan(roi_x)).astype(np.float32) 
        fi = frame_idx[msk]
        si = slot_idx[msk]
        
        teamvec = np.full((5, M, T), -15.0, dtype=np.float32)

        teamvec[0, si, fi] = x
        teamvec[1, si, fi] = y
        teamvec[2, si, fi] = vx
        teamvec[3, si, fi] = vy
        teamvec[4, si, fi] = obs

        ################################################
        #### 【修正版】精简战术特征工程 (Feature Engineering) ####
        ################################################
        
        T_len = teamvec.shape[2]
        new_features = np.full((3, M, T_len), -1.0, dtype=np.float32)
        obs_mask = teamvec[4] == 1.0  
        
        # 1. 绝对速度标量 Speed
        new_features[0][obs_mask] = np.sqrt(teamvec[2][obs_mask]**2 + teamvec[3][obs_mask]**2)
        
        # 2 & 3. 逐帧计算最近队友与对手的距离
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
                
                if len(tm_x) > 1: # 排除自己
                    dists = np.sqrt((tm_x - px)**2 + (tm_y - py)**2)
                    dists = dists[dists > 0.01]
                    if len(dists) > 0:
                        new_features[1, m, t] = np.min(dists)
                        
                if len(opp_x) > 0:
                    dists = np.sqrt((opp_x - px)**2 + (opp_y - py)**2)
                    if len(dists) > 0:
                        new_features[2, m, t] = np.min(dists)
                        
        # 拼接新特征，teamvec 维度变为 (8, M, T)
        teamvec = np.concatenate([teamvec, new_features], axis=0)

        ################################################
        #### BUILD ENCODER INPUT AND DECODER TARGET ####

        #### ENCODER INPUT ####
        # 注意：现在只有 8 个特征了，reshape 后的长度是 8 x 26 = 208
        teamvec = np.ascontiguousarray(np.transpose(teamvec, (2, 0, 1)).reshape(T, -1)) # (T,208)
        logits = np.ascontiguousarray(np.transpose(logits, (2, 0, 1)).reshape(T, -1)) # (T,234)

        # 1(frame) + 208(teamvec) + 234(logits) = 443
        EncoderData = torch.from_numpy(np.concatenate([frame_range[:,None], teamvec, logits], axis=1)) # (T, 443)

        return EncoderData


    def one_hot_encode_with_padding(framesnb, N):

        B, T = framesnb.shape

        one_hot = torch.zeros(B, T, N + 2, dtype=torch.float32)  
        tensor = framesnb.long()
        
        valid_mask = (tensor >= 0) & (tensor <= N)
        one_hot[torch.arange(B).unsqueeze(1), torch.arange(T).unsqueeze(0), tensor] = valid_mask.float()
        
        padding_mask = tensor == -1
        one_hot[torch.arange(B).unsqueeze(1), torch.arange(T).unsqueeze(0), torch.full_like(tensor, N + 1)] = padding_mask.float()
        
        return one_hot

    ##### INSTANTIATE MODEL #####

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

    #### MAKE PREDICTIONS ON FULL HALFTIMES #####

    logits_h5_path = os.path.join(DATA_ROOT, "TAAD_h5_Ensemble_Logits", f'preds_{SET_STATUS}.h5')
    data_h5_path = os.path.join(DATA_ROOT, "data", f'{SET_STATUS}_tactical_data.h5')

    FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, X_POS, Y_POS, X_SPEED, Y_SPEED, ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14)
    PLAYERS_PER_TEAM = 13
    M= 26

    with h5py.File(data_h5_path, 'r') as data_h5_file :
        all_keys = list(data_h5_file.keys())

    all_events = {"keys":[], "events": {}}

    for k in all_keys :

        with h5py.File(data_h5_path, 'r') as data_h5_file, h5py.File(logits_h5_path, 'r') as logits_h5_file:
            datah5 = data_h5_file[k][:].astype(np.float64)
            logits = logits_h5_file[k][:].astype(np.float32)

        data = build_teamvector(datah5, logits)

        start_frame, end_frame = int(data[:,0].min()), int(data[:,0].max())
        frame_range = np.arange(start_frame, end_frame + 1)
        T = frame_range.shape[0]

        ### PAD AND PREP DATA
        # 【修改】将补0的维度从 365 增加到 
        pad_length = 750*math.ceil(data.shape[0]/750) - data.shape[0]
         # 注意这里改成 443
        data = np.concatenate([data, np.zeros((pad_length, 443))], axis=0)
        data = data.reshape(-1,750,443)
        init_frames = data[:,0,0][:, None].copy()
        data[:,:,0] -= (init_frames - 1)
        enc_abs_framenb = data[:,:,0].copy()
        enc_abs_framenb[enc_abs_framenb<0] = -1
        data = data[:,:,1:].copy()

        data = torch.from_numpy(data)
        enc_abs_framenb = torch.from_numpy(enc_abs_framenb)
        src_key_padding_mask = (enc_abs_framenb == -1) 
        src = torch.cat([data, one_hot_encode_with_padding(enc_abs_framenb,750)], dim=-1).float()

        with torch.no_grad() :
            preds = model.forward_autoregressive(src=src.cuda(), src_frames=enc_abs_framenb.cuda(), src_key_padding_mask=src_key_padding_mask.cuda(), max_tgt_len=25)

        action_preds = preds[0].argmax(-1).cpu().numpy() 
        score_preds = preds[0].max(-1)[0].cpu().numpy() 
        roleid_preds = preds[1].argmax(-1).cpu().numpy() 
        frame_preds = preds[2].argmax(-1).cpu().numpy() 
        offset_frames_preds = frame_preds + init_frames

        B = action_preds.shape[0]
    
        raw_events =[]

        for b in range(B):

            if (frame_preds[b].sum() == 0) or ((action_preds[b] == 9).sum() == 0):
                continue

            for t in range(25):

                curr_action = int(action_preds[b, t])
                curr_score  = float(score_preds[b, t])

                if (curr_action == 9) or (curr_action == 8):
                    break

                roleid = int(roleid_preds[b, t])
                frame  = int(offset_frames_preds[b, t])

                if (roleid != 26) and (0 <= frame <= end_frame):
                    cls_id = curr_action + 1   
                    raw_events.append([frame, roleid, cls_id, curr_score])

        T_pred = T

        shirt_by_time = np.full((M, T_pred), -1, dtype=int)

        mask_sn = ~np.isnan(datah5[:, SHIRT_NUMBER])
        if np.any(mask_sn):
            frs_abs  = datah5[mask_sn, FRAME].astype(int)
            ltrs     = datah5[mask_sn, LEFT_TO_RIGHT].astype(int)
            rids     = datah5[mask_sn, ROLE_ID].astype(int)
            shirts   = datah5[mask_sn, SHIRT_NUMBER].astype(int)

            frs_rel = frs_abs - start_frame

            valid = (frs_rel >= 0) & (frs_rel < T_pred) & (rids >= 1) & (rids <= PLAYERS_PER_TEAM)
            frs_rel, ltrs, rids, shirts = frs_rel[valid], ltrs[valid], rids[valid], shirts[valid]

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

        events =[]
        for t_det_abs, m_idx, c_id, s in raw_events:
            t_rel = t_det_abs - start_frame
            if not (0 <= t_rel < T_pred):
                continue
            team_left_right = m_idx // PLAYERS_PER_TEAM
            shirt_number = int(shirt_by_time[m_idx, t_rel])
            events.append([int(t_det_abs), int(team_left_right), int(shirt_number), int(c_id), float(s)])
        
        all_events["keys"].append(k)
        all_events["events"][k] = events

    out_path = os.path.join(DATA_ROOT, r"playbyplay_PRED")
    os.makedirs(out_path, exist_ok=True)
    out_path = os.path.join(out_path, f'playbyplay_DST_Ensemble_{SET_STATUS}_trans_ver2.json')
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_events, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(all_events['keys'])} games, total events = {sum(len(v) for v in all_events['events'].values())}")
    print(f"JSON written to: {out_path}")

