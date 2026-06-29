import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import roi_align
from torchvision.models.video import swin3d_b, Swin3D_B_Weights, swin3d_s, Swin3D_S_Weights

class Swin3D_S_TAAD(nn.Module):
    """ 
    Inputs : sequences of T frames, M sequences of ROIs, M sequences of masks[(B,3,T,352,640), (B,M,T,5), (B,M,T)]
    """
    def __init__(self):
        super().__init__()

        # 1. 载入预训练的 Swin3D-Small
        weights = Swin3D_S_Weights.KINETICS400_V1
        self.backbone = swin3d_s(weights=weights)

        # Swin3D_S 各阶段特征维度:
        # Stage 2 (f2): (B, T/2, H/8, W/8, 192)
        # Stage 3 (f3): (B, T/2, H/16, W/16, 384)
        # Stage 4 (f4): (B, T/2, H/32, W/32, 768)

        # 2. 构建兼容 Small 版本维度的 FPN 结构
        self.up_L32 = nn.Upsample(scale_factor=(1,2,2), mode='trilinear', align_corners=False)
        # 768 (Stage 4) + 384 (Stage 3) = 1152 -> 降维到 384
        self.conv_L16_32 = nn.Conv3d(in_channels=1152, out_channels=384, kernel_size=(1,3,3), padding='same', bias=False)
        self.bn_L16_32 = nn.BatchNorm3d(384)
        
        self.up_L16 = nn.Upsample(scale_factor=(1,2,2), mode='trilinear', align_corners=False)
        # 384 (来自上一层) + 192 (Stage 2) = 576 -> 降维到 192 (为了与原版TAAD分类头对齐)
        self.conv_L8_16 = nn.Conv3d(in_channels=576, out_channels=192, kernel_size=(1,3,3), padding='same', bias=False)
        self.bn_L8_16 = nn.BatchNorm3d(192)

        # 3. 分类头 (保持与原版 TAAD 一致)
        self.avgpool2D = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1 = nn.Conv1d(in_channels=192, out_channels=512, kernel_size=3, padding='same', bias=False)
        self.bn1 = nn.BatchNorm1d(num_features=512)
        self.fc1 = nn.Linear(512, 9)

    def forward(self, in_x):
        x, roi, mask = in_x
        b, c, l, h, w = x.shape

        # --- 提取 Swin3D_S 层级特征 ---
        x_f = self.backbone.patch_embed(x)
        x_f = self.backbone.pos_drop(x_f)
        
        # torchvision 的 features 包含 7 个模块:
        # [0]:Stage 1, [1]:PatchMerging, [2]:Stage 2, [3]:PatchMerging, [4]:Stage 3, [5]:PatchMerging, [6]:Stage 4
        # 输出格式均为 (B, T/2, H, W, C)
        f1 = self.backbone.features[0](x_f) # Stage 1
        x1 = self.backbone.features[1](f1)  # PatchMerging
        
        f2 = self.backbone.features[2](x1)  # Stage 2 -> (B, T/2, 44, 80, 192)
        x2 = self.backbone.features[3](f2)  # PatchMerging
        
        f3 = self.backbone.features[4](x2)  # Stage 3 -> (B, T/2, 22, 40, 384)
        x3 = self.backbone.features[5](f3)  # PatchMerging
        
        f4 = self.backbone.features[6](x3)  # Stage 4 -> (B, T/2, 11, 20, 768)
        f4 = self.backbone.norm(f4)         # 必须应用专属 LayerNorm

        # --- 将通道放到正确的位置 (B, C, T/2, H, W) ---
        f2 = f2.permute(0, 4, 1, 2, 3) # (B, 192, T/2, 44, 80)
        f3 = f3.permute(0, 4, 1, 2, 3) # (B, 384, T/2, 22, 40)
        f4 = f4.permute(0, 4, 1, 2, 3) # (B, 768, T/2, 11, 20)

        # --- FPN 多尺度特征融合 ---
        out_up = self.up_L32(f4)                     # (B, 768, T/2, 22, 40)
        out_up = torch.cat((out_up, f3), dim=1)      # (B, 1152, T/2, 22, 40)
        out_up = F.gelu(self.bn_L16_32(self.conv_L16_32(out_up))) # (B, 384, T/2, 22, 40)

        out_up2 = self.up_L16(out_up)                 # (B, 384, T/2, 44, 80)
        out_up2 = torch.cat((out_up2, f2), dim=1)     # (B, 576, T/2, 44, 80)
        final_feat = F.gelu(self.bn_L8_16(self.conv_L8_16(out_up2))) # (B, 192, T/2, 44, 80)

        # --- 时间维度插值上采样，匹配原输入帧数 T ---
        final_feat = F.interpolate(final_feat, size=(l, h//8, w//8), mode='trilinear', align_corners=False) 
        
        _, _, _, fh, fw = final_feat.shape
        x_feat = final_feat.permute(0,2,1,3,4).reshape(-1, 192, fh, fw) # (B*T, 192, 44, 80)

        # --- 区域池化 (ROI Align) ---
        _, M, _, _ = roi.shape
        roi_flat = roi.permute(0,2,1,3).reshape(-1,5) # (B*T*M, 5)
        f_num = roi_flat[:,0]
        
        batch_indices = torch.arange(b).repeat_interleave(l * M).to(x.device)
        roi_flat[:,0] = f_num + batch_indices * l

        x_roi = roi_align(x_feat, roi_flat, (4,2), 0.125) # (B*T*M, 192, 4, 2)
        x_roi = self.avgpool2D(x_roi).squeeze(-1).squeeze(-1).reshape(b, l, M, 192).permute(0, 2, 3, 1).reshape(b*M, 192, l) 
        
        # 掩码应用
        x_roi = x_roi * (mask.reshape(b*M, l).unsqueeze(1)) 
        
        # --- 动作分类头 ---
        x_out = F.gelu(self.bn1(self.conv1(x_roi))) # (B*M, 512, T)
        x_out = self.fc1(x_out.permute(0,2,1))      # (B*M, T, 9)

        return x_out.reshape(b, M, l, 9).permute(0,3,1,2) # (B, 9, M, T)

class Swin3D_B_TAAD(nn.Module):
    """ 
    Inputs : sequences of T frames, M sequences of ROIs, M sequences of masks[(B,3,T,352,640), (B,M,T,5), (B,M,T)]
    """
    def __init__(self):
        super().__init__()

        # 1. 载入预训练的 Swin3D-Base
        weights = Swin3D_B_Weights.KINETICS400_V1
        self.backbone = swin3d_b(weights=weights)

        # 2. 重新构建兼容 Base 版本维度的 FPN 结构
        self.up_L32 = nn.Upsample(scale_factor=(1,2,2), mode='trilinear', align_corners=False)
        # 1024 (Stage 4) + 512 (Stage 3) = 1536 -> 降维到 512
        self.conv_L16_32 = nn.Conv3d(in_channels=1536, out_channels=512, kernel_size=(1,3,3), padding='same', bias=False)
        self.bn_L16_32 = nn.BatchNorm3d(512)
        
        self.up_L16 = nn.Upsample(scale_factor=(1,2,2), mode='trilinear', align_corners=False)
        # 512 (来自上一层) + 256 (Stage 2) = 768 -> 降维到 192 (为了与原版TAAD分类头对齐)
        self.conv_L8_16 = nn.Conv3d(in_channels=768, out_channels=192, kernel_size=(1,3,3), padding='same', bias=False)
        self.bn_L8_16 = nn.BatchNorm3d(192)

        # 3. 分类头 (保持与原版 TAAD 一致)
        self.avgpool2D = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1 = nn.Conv1d(in_channels=192, out_channels=512, kernel_size=3, padding='same', bias=False)
        self.bn1 = nn.BatchNorm1d(num_features=512)
        self.fc1 = nn.Linear(512, 9)

    def forward(self, in_x):
        x, roi, mask = in_x
        b, c, l, h, w = x.shape

        # --- 提取 Swin3D_B 层级特征 ---
        x_f = self.backbone.patch_embed(x)
        x_f = self.backbone.pos_drop(x_f)
        
        # torchvision的 features 包含 7 个模块:
        # [0]:Stage 1, [1]:PatchMerging, [2]:Stage 2, [3]:PatchMerging,[4]:Stage 3, [5]:PatchMerging, [6]:Stage 4
        # 输出的 Tensor 格式都是 (B, T/2, H, W, C)
        f1 = self.backbone.features[0](x_f) # Stage 1 
        x1 = self.backbone.features[1](f1)  # PatchMerging
        
        f2 = self.backbone.features[2](x1)  # Stage 2 -> (B, T/2, 44, 80, 256)
        x2 = self.backbone.features[3](f2)  # PatchMerging
        
        f3 = self.backbone.features[4](x2)  # Stage 3 -> (B, T/2, 22, 40, 512)
        x3 = self.backbone.features[5](f3)  # PatchMerging
        
        f4 = self.backbone.features[6](x3)  # Stage 4 -> (B, T/2, 11, 20, 1024)
        f4 = self.backbone.norm(f4)         # Stage 4 带有专属的 LayerNorm，必须应用

        # --- 将通道放到正确的位置 (B, C, T, H, W) 以适配 Conv3d 和 Upsample ---
        f2 = f2.permute(0, 4, 1, 2, 3) # (B, 256, T/2, 44, 80)
        f3 = f3.permute(0, 4, 1, 2, 3) # (B, 512, T/2, 22, 40)
        f4 = f4.permute(0, 4, 1, 2, 3) # (B, 1024, T/2, 11, 20)

        # --- FPN 多尺度特征融合 ---
        out_up = self.up_L32(f4)                     # (B, 1024, T/2, 22, 40)
        out_up = torch.cat((out_up, f3), dim=1)      # (B, 1536, T/2, 22, 40)
        out_up = F.gelu(self.bn_L16_32(self.conv_L16_32(out_up))) # (B, 512, T/2, 22, 40)

        out_up2 = self.up_L16(out_up)                 # (B, 512, T/2, 44, 80)
        out_up2 = torch.cat((out_up2, f2), dim=1)     # (B, 768, T/2, 44, 80)
        final_feat = F.gelu(self.bn_L8_16(self.conv_L8_16(out_up2))) # (B, 192, T/2, 44, 80)

        # --- 时间维度插值上采样，匹配原输入帧数 T ---
        final_feat = F.interpolate(final_feat, size=(l, h//8, w//8), mode='trilinear', align_corners=False) 
        
        _, _, _, fh, fw = final_feat.shape
        x_feat = final_feat.permute(0,2,1,3,4).reshape(-1, 192, fh, fw) # (B*T, 192, 44, 80)

        # --- 区域池化 (ROI Align) ---
        _, M, _, _ = roi.shape
        roi_flat = roi.permute(0,2,1,3).reshape(-1,5) # (B*T*M, 5)
        f_num = roi_flat[:,0]
        
        batch_indices = torch.arange(b).repeat_interleave(l * M).to(x.device)
        roi_flat[:,0] = f_num + batch_indices * l

        x_roi = roi_align(x_feat, roi_flat, (4,2), 0.125) # (B*T*M, 192, 4, 2)
        x_roi = self.avgpool2D(x_roi).squeeze(-1).squeeze(-1).reshape(b, l, M, 192).permute(0, 2, 3, 1).reshape(b*M, 192, l) 
        
        # 掩码应用 (屏蔽无效bbox)
        x_roi = x_roi * (mask.reshape(b*M, l).unsqueeze(1)) 
        
        # --- 动作分类头 ---
        x_out = F.gelu(self.bn1(self.conv1(x_roi))) # (B*M, 512, T)
        x_out = self.fc1(x_out.permute(0,2,1))      # (B*M, T, 9)

        return x_out.reshape(b, M, l, 9).permute(0,3,1,2) # (B, 9, M, T)