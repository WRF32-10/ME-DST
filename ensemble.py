import os
import argparse
import numpy as np
from tqdm import tqdm
from scipy.ndimage import gaussian_filter1d

def parse_args():
    p = argparse.ArgumentParser(description="Ensemble X3D and Swin3D logits with Temporal Smoothing")

    # 你的 X3D-L 预测结果存放路径
    p.add_argument("--dir_x3d", type=str, default="./TAAD_predictions_L", help="Directory containing X3D avg_logits_*.npy files")
    # 你的 Swin3D_S 预测结果存放路径
    p.add_argument("--dir_swin", type=str, default="./TAAD_Swin3D_predictions_04042026",help="Directory containing Swin3D avg_logits_*.npy files")
    # 融合后的输出路径
    p.add_argument("--dir_out", type=str, default="./TAAD_Ensemble_Logits", help="Directory to save fused logits")
    
    # 权重设置 (建议 X3D 权重略高，因为它 Precision 高，作为主导)
    p.add_argument("--weight_x3d", type=float, default=0.6, help="Weight for X3D model")
    p.add_argument("--weight_swin", type=float, default=0.4, help="Weight for Swin3D model")
    
    # 一维高斯平滑的 Sigma 值 (设为 0 则不使用)。
    # Sigma=1.0 或 1.5 能非常有效地消除 Swin3D 的时间毛刺
    p.add_argument("--sigma", type=float, default=1.5, help="Sigma for 1D Gaussian Temporal Smoothing")

    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()

    DIR_X3D = args.dir_x3d
    DIR_SWIN = args.dir_swin
    DIR_OUT = args.dir_out
    W_X3D = args.weight_x3d
    W_SWIN = args.weight_swin
    SIGMA = args.sigma

    os.makedirs(DIR_OUT, exist_ok=True)

    print(f"[INFO] Ensembling parameters:")
    print(f"       X3D Weight:  {W_X3D}")
    print(f"       Swin Weight: {W_SWIN}")
    print(f"       Gaussian Smoothing Sigma: {SIGMA}")

    # 获取所有的 npy 文件列表
    files_x3d =[f for f in os.listdir(DIR_X3D) if f.startswith("avg_logits_") and f.endswith(".npy")]
    
    if len(files_x3d) == 0:
        print(f"[ERROR] No avg_logits_*.npy files found in {DIR_X3D}")
        exit(1)

    print(f"[INFO] Found {len(files_x3d)} files to process. Starting ensemble...")

    for file_name in tqdm(files_x3d):
        path_x3d = os.path.join(DIR_X3D, file_name)
        path_swin = os.path.join(DIR_SWIN, file_name)

        if not os.path.exists(path_swin):
            print(f"[WARNING] Missing corresponding Swin3D file for {file_name}. Skipping...")
            continue

        # 1. 加载 Logits (格式:[9, 26, T])
        # 使用 float32 计算，防止 float16 溢出
        logits_x3d = np.load(path_x3d).astype(np.float32)
        logits_swin = np.load(path_swin).astype(np.float32)

        # 2. 长度对齐 (防止某些视频因为 padding 差异导致最后一两帧 T 不一致)
        T_x3d = logits_x3d.shape[2]
        T_swin = logits_swin.shape[2]
        min_T = min(T_x3d, T_swin)

        if T_x3d != T_swin:
            logits_x3d = logits_x3d[:, :, :min_T]
            logits_swin = logits_swin[:, :, :min_T]

        # 3. 对 Swin3D 的 Logits 进行一维高斯平滑 (消除时间降采样带来的锯齿毛刺)
        if SIGMA > 0:
            # axis=-1 表示只在时间维度 T 上进行平滑
            logits_swin = gaussian_filter1d(logits_swin, sigma=SIGMA, axis=-1)
            # X3D 也可以稍微平滑一下，但通常 X3D 自身的时间定位已经很好，这里我们对整体融合前做针对性平滑
            # logits_x3d = gaussian_filter1d(logits_x3d, sigma=0.5, axis=-1) 

        # 4. 加权融合 (Weighted Average)
        fused_logits = (W_X3D * logits_x3d + W_SWIN * logits_swin) / (W_X3D + W_SWIN)

        # 5. 保存结果 (转回 float16 节省磁盘和内存，完全适配下游的 DST 模型)
        fused_logits = fused_logits.astype(np.float16)
        out_path = os.path.join(DIR_OUT, file_name)
        
        with open(out_path, 'wb') as f:
            np.save(f, fused_logits)

    print(f"[SUCCESS] Ensemble completed! Fused logits saved to: {DIR_OUT}")
    print(f"[NEXT STEP] You can now point your DST Dataset to this directory.")