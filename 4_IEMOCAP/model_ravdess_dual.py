import torch
import torch.nn as nn
import torchaudio
import timm
from transformers import WavLMModel

# ==========================================
# 1. 注意力组件 (CBAM & SEBlock)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))

class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=4, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_channels, ratio=ratio) 
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)

class SEBlock(nn.Module):
    """通道重标定：动态放大情绪关键通道的权重"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.size()
        y = self.fc(self.avg_pool(x.unsqueeze(-1)).view(b, c)).view(b, c)
        return x * y

# ==========================================
# 2. 满血版双分支跨模态融合网络
# ==========================================
class DualBranchCrossAttnNet(nn.Module):
    def __init__(self, num_classes=8): # RAVDESS 8分类
        super().__init__()

       # ------------------------------------------
        # 🧠 左手：语义/韵律上下文流 (WavLM)
        # ------------------------------------------
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        
        # 🌟 核心松绑 1：解冻 WavLM 的最后 2 层，让它能根据 IEMOCAP 的文本语境学习！
        for name, param in self.wavlm.named_parameters():
            if "encoder.layers.10" in name or "encoder.layers.11" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
            
        self.semantic_proj = nn.Sequential(
            nn.Conv1d(768, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3) # 🌟 核心松绑 2：把 0.5 降到 0.3
        )

        # ------------------------------------------
        # 👂 右手：声学物理流 (MobileViT)
        # ------------------------------------------
        # 内部提取三通道声学真彩图
        self.mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64, n_fft=1024, hop_length=256)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=12)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=30)
        
        self.acoustic_backbone = timm.create_model('mobilevit_xs', pretrained=True, in_chans=3, num_classes=256, drop_path_rate=0.2)
        
        # 植入 CBAM 过滤底噪
        original_stem = self.acoustic_backbone.stem
        self.acoustic_backbone.stem = nn.Sequential(original_stem, CBAM(in_channels=16))
        
        # 🌟 浅层冻结策略：冻结 MobileViT 的前一半特征提取层
        frozen_layers = ['stem', 'stages.0', 'stages.1', 'stages.2']
        for name, param in self.acoustic_backbone.named_parameters():
            if any(fl in name for fl in frozen_layers):
                param.requires_grad = False
                
        # 植入 SEBlock 进行通道重标定
        self.se_block = SEBlock(channel=256)

        # ImageNet 标准化参数
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # ------------------------------------------
        # ⚛️ 融合中枢：Cross-Attention
        # ------------------------------------------
        # Query = Semantic (WavLM), Key/Value = Acoustic (MobileViT)
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True, dropout=0.3)
        
        # 🛡️ 铁血防过拟合分类头
        self.classifier = nn.Sequential(
            nn.Linear(256 + 256 + 256, 512), # Semantic + Acoustic + CrossAttn
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.4), # 🌟 极其苛刻的 0.7 丢弃率
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # x: [Batch, Time] (原始波形 48000)

        # ====================
        # 1. 语义流 (WavLM)
        # ====================
        with torch.no_grad():
            wavlm_out = self.wavlm(x).last_hidden_state # [B, T_w, 768]
        s_feat = self.semantic_proj(wavlm_out.transpose(1, 2)) # [B, 256]

        # ====================
        # 2. 声学流 (RGB Acoustic)
        # ====================
        mel = self.mel_transform(x)
        log_mel = torch.log(mel + 1e-6)
        
        # 强力 SpecAugment
        if self.training:
            log_mel = self.time_mask(self.freq_mask(log_mel))
            
        delta = torchaudio.functional.compute_deltas(log_mel)
        delta2 = torchaudio.functional.compute_deltas(delta)
        
        rgb = torch.stack([log_mel, delta, delta2], dim=1) # [B, 3, 64, T_m]
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-5)
        rgb = (rgb - self.mean) / self.std
        
        a_feat = self.acoustic_backbone(rgb) # [B, 256]
        a_feat = self.se_block(a_feat)       # [B, 256]

        # ====================
        # 3. Cross-Attention 融合
        # ====================
        # 增加序列维度用于 Attention: [B, 1, 256]
        query = s_feat.unsqueeze(1) 
        key = a_feat.unsqueeze(1)
        value = a_feat.unsqueeze(1)
        
        # 语义去 Query 声学特征
        attn_out, _ = self.cross_attn(query, key, value) 
        attn_out = attn_out.squeeze(1) # [B, 256]
        
        # ====================
        # 4. 融合与分类
        # ====================
        # 将三股力量交织在一起
        fused = torch.cat([s_feat, a_feat, attn_out], dim=1) # [B, 768]
        logits = self.classifier(fused)
        
        return logits

if __name__ == "__main__":
    model = DualBranchCrossAttnNet(num_classes=8)
    dummy_wav = torch.randn(4, 48000)
    out = model(dummy_wav)
    print(f"✅ 模型构建成功，输出维度: {out.shape} (期望 [4, 8])")