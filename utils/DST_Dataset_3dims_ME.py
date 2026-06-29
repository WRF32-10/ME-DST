import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torchvision
torchvision.disable_beta_transforms_warning()


class DST_Dataset(Dataset):
    """Multi-Entity dataset with original 3-dim geometric features.
    teamvec: 5 raw + 3 engineered = 8 channels. logits: 9 channels.
    Per-player: (T, 26, 17)"""

    def __init__(self, data_root, set_status='train', sequence_length=750, repeat=200):
        self.data_root = data_root; self.max_action_length = sequence_length
        self.set_status = set_status; self.repeat = repeat
        if self.set_status == 'train':
            self.logits_h5_path = os.path.join(data_root, "TAAD_h5_Ensemble_Logits", "preds_train.h5")
            self.data_h5_path = os.path.join(data_root, "data", "train_tactical_data.h5")
        else:
            self.logits_h5_path = os.path.join(data_root, "TAAD_h5_Ensemble_Logits", "preds_val.h5")
            self.data_h5_path = os.path.join(data_root, "data", "val_tactical_data.h5")
        tmp_h5_file = h5py.File(self.data_h5_path, 'r')
        self.list_gmids = list(tmp_h5_file.keys())
        self.picklist = [gm for _ in range(repeat) for gm in self.list_gmids]
        self.RNG = np.random.default_rng(345)

    def __len__(self): return len(self.picklist)

    def __getitem__(self, index):
        p_flip = np.random.random()
        FRAME, PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, \
            X_POS, Y_POS, X_SPEED, Y_SPEED, ROI_X, ROI_Y, ROI_WIDTH, ROI_HEIGHT, CLS = range(14)
        curr_key = self.picklist[index]
        with h5py.File(self.data_h5_path, 'r') as df, h5py.File(self.logits_h5_path, 'r') as lf:
            data = df[curr_key][:].astype(np.float64)
            logits = lf[curr_key][:].astype(np.float32)
        data_min = int(data[:, FRAME].min()); data_max = int(data[:, FRAME].max())
        logits_T = int(logits.shape[2])
        latest_start = min(data_max - self.max_action_length + 1, logits_T - self.max_action_length)
        assert latest_start > data_min
        start_frame = np.random.choice(np.arange(data_min, latest_start - 1))
        frame_range = np.arange(start_frame, start_frame + self.max_action_length, dtype=np.int32)
        data = data[(data[:, FRAME] >= frame_range[0]) & (data[:, FRAME] <= frame_range[-1])]
        logits = logits[:, :, frame_range[0]:(frame_range[-1] + 1)]
        action_data = data[data[:, CLS] != 0][:, [FRAME, LEFT_TO_RIGHT, ROLE_ID, CLS]].copy()

        T = len(frame_range); M = 26
        frame_raw = data[:, FRAME].astype(np.int32); frame_idx = frame_raw - frame_range[0]
        role_idx = data[:, ROLE_ID].astype(np.int32) - 1
        slot_idx = data[:, LEFT_TO_RIGHT].astype(np.int32) * 13 + role_idx
        msk = (frame_idx >= 0) & (frame_idx < T) & (role_idx >= 0) & (role_idx < 13) & (slot_idx >= 0) & (slot_idx < M)
        x = data[msk, X_POS].astype(np.float32); y = data[msk, Y_POS].astype(np.float32)
        vx = data[msk, X_SPEED].astype(np.float32); vy = data[msk, Y_SPEED].astype(np.float32)
        roi_x = data[msk, ROI_X]; obs = (~np.isnan(roi_x)).astype(np.float32)
        fi, si = frame_idx[msk], slot_idx[msk]
        teamvec = np.full((5, M, T), -15.0, dtype=np.float32)
        teamvec[0, si, fi] = x; teamvec[1, si, fi] = y
        teamvec[2, si, fi] = vx; teamvec[3, si, fi] = vy; teamvec[4, si, fi] = obs

        # Symmetry augmentation (same as DST_Dataset_ME.py)
        if (0.25 < p_flip <= 0.5) and self.set_status == 'train':
            sm = np.array([13,25,17,16,15,19,18,20,21,23,22,24,14,0,12,4,3,2,6,5,7,8,10,9,11,1], dtype=np.int32)
            logits = logits[:, sm, :].copy(); teamvec = teamvec[:, sm, :].copy()
            vm = teamvec[0] != -15.0; teamvec[0][vm] = 1 - teamvec[0][vm]; teamvec[2][vm] = -teamvec[2][vm]
            im = np.empty(26, dtype=np.int32); im[sm] = np.arange(26)
            ns = im[action_data[:,1].astype(np.int32)*13 + action_data[:,2].astype(np.int32)-1]
            action_data[:,1] = ns // 13; action_data[:,2] = ns % 13 + 1
        elif (0.5 < p_flip <= 0.75) and self.set_status == 'train':
            sm = np.array([0,12,4,3,2,6,5,7,8,10,9,11,1,13,25,17,16,15,19,18,20,21,23,22,24,14], dtype=np.int32)
            logits = logits[:, sm, :].copy(); teamvec = teamvec[:, sm, :].copy()
            vm = teamvec[0] != -15.0; teamvec[1][vm] = 1 - teamvec[1][vm]; teamvec[3][vm] = -teamvec[3][vm]
            im = np.empty(26, dtype=np.int32); im[sm] = np.arange(26)
            ns = im[action_data[:,1].astype(np.int32)*13 + action_data[:,2].astype(np.int32)-1]
            action_data[:,1] = ns // 13; action_data[:,2] = ns % 13 + 1
        elif p_flip > 0.75 and self.set_status == 'train':
            sm = np.array([13,14,15,16,17,18,19,20,21,22,23,24,25,0,1,2,3,4,5,6,7,8,9,10,11,12], dtype=np.int32)
            logits = logits[:, sm, :].copy(); teamvec = teamvec[:, sm, :].copy()
            vm = teamvec[0] != -15.0; teamvec[0][vm] = 1-teamvec[0][vm]; teamvec[1][vm] = 1-teamvec[1][vm]
            teamvec[2][vm] = -teamvec[2][vm]; teamvec[3][vm] = -teamvec[3][vm]
            im = np.empty(26, dtype=np.int32); im[sm] = np.arange(26)
            ns = im[action_data[:,1].astype(np.int32)*13 + action_data[:,2].astype(np.int32)-1]
            action_data[:,1] = ns // 13; action_data[:,2] = ns % 13 + 1

        # === ORIGINAL 3-DIM FEATURES ===
        T_len = teamvec.shape[2]; N_NEW = 3
        new_features = np.full((N_NEW, M, T_len), -1.0, dtype=np.float32)
        obs_mask = teamvec[4] == 1.0
        new_features[0][obs_mask] = np.sqrt(teamvec[2][obs_mask]**2 + teamvec[3][obs_mask]**2)
        for t in range(T_len):
            t0m = obs_mask[0:13,t]; t1m = obs_mask[13:26,t]
            t0x = teamvec[0,0:13,t][t0m]; t0y = teamvec[1,0:13,t][t0m]
            t1x = teamvec[0,13:26,t][t1m]; t1y = teamvec[1,13:26,t][t1m]
            for m in range(M):
                if not obs_mask[m,t]: continue
                px, py = teamvec[0,m,t], teamvec[1,m,t]; t0 = m < 13
                tx, ty = (t0x, t0y) if t0 else (t1x, t1y)
                ox, oy = (t1x, t1y) if t0 else (t0x, t0y)
                if len(tx) > 1:
                    d = np.sqrt((tx-px)**2+(ty-py)**2); d = d[d>0.01]
                    if len(d) > 0: new_features[1,m,t] = np.min(d)
                if len(ox) > 0:
                    d = np.sqrt((ox-px)**2+(oy-py)**2)
                    if len(d) > 0: new_features[2,m,t] = np.min(d)
        teamvec = np.concatenate([teamvec, new_features], axis=0)  # (8, 26, T)

        # === BUILD MULTI-ENTITY INPUT ===
        teamvec_pp = np.ascontiguousarray(np.transpose(teamvec, (2, 1, 0)))  # (T, 26, 8)
        logits_pp = np.ascontiguousarray(np.transpose(logits, (2, 1, 0)))      # (T, 26, 9)
        EncoderData = torch.from_numpy(np.concatenate([teamvec_pp, logits_pp], axis=-1))  # (T, 26, 17)

        Encoder_abs_frame_nb = frame_range.copy()
        minF = Encoder_abs_frame_nb.min(); Encoder_abs_frame_nb -= (minF - 1)

        # === DECODER TARGET ===
        N = action_data.shape[0]
        SOS_T = np.zeros((1,10)); EOS_T = np.zeros((1,10)); NEU_T = np.zeros((1,27))
        SOS_T[0,-2]=1; EOS_T[0,-1]=1; NEU_T[0,-1]=1
        if N > 0:
            daf = action_data[:,0].astype(np.int32).copy(); daf -= (minF - 1)
            drl = np.zeros((N,27), dtype=np.float32); dal = np.zeros((N,10), dtype=np.float32)
            tlr=action_data[:,1].astype(np.int64); sr=action_data[:,2].astype(np.int64)-1
            cl=action_data[:,3].astype(np.int64)-1; ix=tlr*13+sr
            v=(tlr>=0)&(tlr<=1)&(sr>=0)&(sr<13)&(cl>=0)&(cl<10); rw=np.arange(N)[v]
            drl[rw,ix[v]]=1.0; dal[rw,cl[v]]=1.0
            daf=np.concatenate([[0],daf,[daf[-1]+1]])
            dal=np.concatenate([SOS_T,dal,EOS_T],axis=0); drl=np.concatenate([NEU_T,drl,NEU_T],axis=0)
        else:
            daf=np.array([0,Encoder_abs_frame_nb[-1]+1])
            dal=np.concatenate([SOS_T,EOS_T],axis=0); drl=np.concatenate([NEU_T,NEU_T],axis=0)
        return [EncoderData, torch.from_numpy(Encoder_abs_frame_nb),
                torch.from_numpy(drl), torch.from_numpy(daf), torch.from_numpy(dal)]


def collate_fn(batch):
    enc_data, enc_abs_frame, dec_role_id, dec_abs_frame, dec_ac_labels = zip(*batch)
    enc_length = torch.from_numpy(np.array([t.shape[0] for t in enc_data])).long()
    dec_length = torch.from_numpy(np.array([t.shape[0] for t in dec_ac_labels])).long()
    enc_data = pad_sequence(enc_data, batch_first=True, padding_value=0.0)
    enc_abs_frame = pad_sequence(enc_abs_frame, batch_first=True, padding_value=-1)
    dec_role_id = pad_sequence(dec_role_id, batch_first=True, padding_value=0)
    dec_abs_frame = pad_sequence(dec_abs_frame, batch_first=True, padding_value=-1)
    dec_ac_labels = pad_sequence(dec_ac_labels, batch_first=True, padding_value=0)
    return enc_data, enc_abs_frame, enc_length, dec_role_id, dec_abs_frame, dec_ac_labels, dec_length
