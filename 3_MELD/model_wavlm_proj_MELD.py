import torch
import torch.nn as nn
import torchaudio
import timm
from transformers import WavLMModel

# ==========================================
# 🌟 秘术二：注意力池化层 (Attention Pooling)
# 取代传统的平均池化，自动捕捉情感爆发点
# ==========================================
class AttentionPooling(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, in_dim // 4),
            nn.Tanh(),
            nn.Linear(in_dim // 4, 1)
        )

    def forward(self, x, mask=None):
        # x: [B, T, D], mask: [B, T]
        attn_logits = self.attn(x) # [B, T, 1]
        if mask is not None:
            # 屏蔽 padding 部分
            attn_logits = attn_logits.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        
        weights = torch.softmax(attn_logits, dim=1) # [B, T, 1]
        return (x * weights).sum(dim=1) # [B, D]

# ==========================================
# 🌟 满血版双流架构：WavLM 语义流 + MobileViT 声学流 (优化版)
# ==========================================
class MultiModalFusionNet(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()

        # ------------------------------------------
        # 流派 1：WavLM 语义流 (解冻后两层)
        # ------------------------------------------
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        # 🌟 优化六：局部解冻策略 (Layer 10 & 11)
        for name, param in self.wavlm.named_parameters():
            if "encoder.layers.10" in name or "encoder.layers.11" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.attn_pool = AttentionPooling(768)
        self.wavlm_proj = nn.Sequential(
            nn.Linear(768, 128),
            nn.BatchNorm1d(128),
            nn.GELU()
        )

        # ------------------------------------------
        # 流派 2：声学流 (Log-Mel + Delta + Energy)
        # ------------------------------------------
        # 🌟 优化八：提升分辨率 (n_mels=80, hop_length=160)
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_mels=80, n_fft=1024, hop_length=160
        )
        # 🌟 新增：抗过拟合神器 SpecAugment
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=15)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=35)

        self.mobilevit = timm.create_model(
            'mobilevit_xs',
            pretrained=True,  
            in_chans=3,       
            num_classes=128,  
            drop_path_rate=0.2 
        )

        # 🌟 优化四：ImageNet 标准化常量
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # ------------------------------------------
        # 🌟 优化五：门控融合 (Gate Fusion)
        # ------------------------------------------
        self.gate_fc = nn.Sequential(
            nn.Linear(128 + 128, 128),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Linear(128, num_classes)
        # 🌟 优化二：Multi-Sample Dropout
        self.dropouts = nn.ModuleList([nn.Dropout(0.2 + 0.1 * i) for i in range(5)])

    def forward(self, x):
        # x: [Batch, Time] (例如 64000)

        # 1. 🌟 生成 Attention Mask 
        # (顺便解决上面的 UserWarning，其实那个警告是 PyTorch 的版本通病，不影响计算)
        mask = (x != 0).long() # [B, Time]

        # 2. 语义流：WavLM + Attention Pooling
        wavlm_out = self.wavlm(x, attention_mask=mask).last_hidden_state # [B, T_w, 768]
        T_w = wavlm_out.shape[1] # 动态获取真正的帧数 (通常是 199)
        
        # 🌟 核心修复：动态对齐 Mask，完美匹配 T_w
        wavlm_mask = mask[:, ::320] # 按步长降采样
        if wavlm_mask.shape[1] > T_w:
            wavlm_mask = wavlm_mask[:, :T_w] # 如果多了，截断
        elif wavlm_mask.shape[1] < T_w:
            import torch.nn.functional as F
            wavlm_mask = F.pad(wavlm_mask, (0, T_w - wavlm_mask.shape[1]), value=0) # 如果少了，补0对齐
            
        # 安全进行池化
        s_feat = self.attn_pool(wavlm_out, wavlm_mask) 
        semantic_feat = self.wavlm_proj(s_feat) 

        # ===============================================
        # 3. 声学流：优化版三通道图像 [Log-Mel, Delta, Energy]
        # (这部分代码保持你原来的样子不变即可)
        # ===============================================
        mel = self.mel_transform(x)
        log_mel = torch.log(mel + 1e-6)
        
        if self.training:
            log_mel = self.freq_mask(log_mel)
            log_mel = self.time_mask(log_mel)
            
        delta = torchaudio.functional.compute_deltas(log_mel)
        energy = torch.mean(mel, dim=1, keepdim=True).repeat(1, 80, 1) 
        
        rgb = torch.stack([log_mel, delta, energy], dim=1) 

        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
        rgb = (rgb - self.mean) / self.std
        
        acoustic_feat = self.mobilevit(rgb) 

        # 4. 融合阶段
        combined = torch.cat([semantic_feat, acoustic_feat], dim=1)
        gate = self.gate_fc(combined)
        fused = gate * semantic_feat + (1 - gate) * acoustic_feat
        
        # 5. 分类输出
        logits = torch.mean(torch.stack([self.classifier(d(fused)) for d in self.dropouts], dim=0), dim=0)
        return logits