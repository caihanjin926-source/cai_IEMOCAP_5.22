import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ==========================================
# 1. 2D 空间频谱特征清洗机 (CBAM)
# ==========================================
class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.sa = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        x = x * self.ca(x)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sa(torch.cat([avg_out, max_out], dim=1))

# ==========================================
# 2. 带有严格正规化约束的时序多头交互引擎
# ==========================================
class RegularizedTemporalAttention(nn.Module):
    def __init__(self, dim=256, num_heads=8, dropout=0.4): # 🌟 加大自适应 Dropout 压制过拟合
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        # 🌟 引入可学习的交互缩放因子，防止梯度在未见的 Session 上暴走
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, q, k, v):
        attn_out, _ = self.mha(q, k, v)
        return self.norm(q + self.gamma * self.dropout(attn_out))

# ==========================================
# 3. 多尺度时序卷积网络 (TCN)
# ==========================================
class MultiScaleTemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 3
        self.conv_s = nn.Conv1d(in_channels, mid, kernel_size=3, padding=1)
        self.conv_m = nn.Conv1d(in_channels, mid, kernel_size=5, padding=2)
        self.conv_l = nn.Conv1d(in_channels, out_channels - 2*mid, kernel_size=7, padding=3)
        self.fusion = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1), nn.BatchNorm1d(out_channels), nn.GELU())
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        multi_scale = torch.cat([self.conv_s(x), self.conv_m(x), self.conv_l(x)], dim=1)
        return self.fusion(multi_scale) + self.residual(x)

# ==========================================
# 👑 4. 终极抗过拟合时序多模态交互巨兽
# ==========================================
class AudioTextMultimodalNet(nn.Module):
    def __init__(self, num_classes=4, use_contrastive=False):
        super().__init__()
        self.use_contrastive = False

        # 4.1 语音语义流 (WavLM) -> 保留时序维度
        self.semantic_stem = nn.Sequential(
            nn.Dropout(0.4),
            nn.Conv1d(768, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU()
        )
        self.temporal_enhance = MultiScaleTemporalConv(256, 256)

        # 4.2 语音声学流 (MobileViT)
        self.acoustic_backbone = timm.create_model('mobilevit_xs', pretrained=True, in_chans=3, num_classes=0, drop_path_rate=0.3)
        self.acoustic_cbam = CBAM(in_channels=384, ratio=16)
        self.acoustic_proj = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        # 极其严格地冻结主干深层结构，强制锁定底层特征感知
        for name, param in self.acoustic_backbone.named_parameters():
            if any(fl in name for fl in ['stages.1', 'stages.2', 'stages.3', 'stages.4']):
                param.requires_grad = False

        # 4.3 文本流 (MobileBERT)
        self.text_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU()
        )

        # 4.4 严格正规化的两阶段交互阵列
        self.audio_seq_attn = RegularizedTemporalAttention(dim=256, num_heads=8, dropout=0.4)
        self.audio_merge = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.multimodal_seq_attn = RegularizedTemporalAttention(dim=256, num_heads=8, dropout=0.4)

        # 🌟 4.5 新增：多模态协同重标定门控 (GMU-Lite)
        # 彻底解决 Happy/Excited 的过度拟合问题，给 Neutral 留出决策空间
        self.synergy_gate = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.Sigmoid()
        )

        # 4.6 铁血抗过拟合分类器
        self.final_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.7), # 🌟 将全局 Dropout 推向极限 0.7 封死过拟合
            nn.Linear(128, num_classes)
        )

    def forward(self, x_wavlm, x_rgb, x_text):
        # 1. 语义序列提取 -> [B, 100, 256]
        feat_sem_raw = self.semantic_stem(x_wavlm)               
        feat_sem_enhanced = self.temporal_enhance(feat_sem_raw)   
        feat_semantic = feat_sem_enhanced.transpose(1, 2)         
        
        # 2. 声学序列提取 -> [B, H*W, 256]
        feat_acou_raw = self.acoustic_backbone.forward_features(x_rgb)  
        feat_acou_cleaned = self.acoustic_cbam(feat_acou_raw)
        feat_acou_mapped = self.acoustic_proj(feat_acou_cleaned)        
        feat_acoustic = feat_acou_mapped.flatten(2).transpose(1, 2)
        
        # 3. 文本序列扩展 -> [B, 1, 256]
        feat_text = self.text_proj(x_text).unsqueeze(1)                 

        # 🌟 4. 强力模态阻断数据增强 (Modality Dropout)
        # 将阻断概率大幅拉高至 30%，强行粉碎模型对单一文本模态的绝对依赖
        if self.training:
            rand_val = torch.rand(1).item()
            if rand_val < 0.30: 
                feat_text = torch.zeros_like(feat_text)
            elif rand_val < 0.45: 
                feat_acoustic = torch.zeros_like(feat_acoustic)

        # 5. 两阶段交互运算
        # 阶段一：音频时序提纯 [B, 100, 256]
        attended_acoustic = self.audio_seq_attn(q=feat_semantic, k=feat_acoustic, v=feat_acoustic)
        feat_audio_summary = self.audio_merge(torch.cat([feat_semantic, attended_acoustic], dim=-1)) 

        # 阶段二：跨模态时序检索 [B, 1, 256]
        attended_audio = self.multimodal_seq_attn(q=feat_text, k=feat_audio_summary, v=feat_audio_summary)
        
        # 🌟 6. 门控协同融合：动态平衡文本与检索后的音频特征
        h_text = feat_text.squeeze(1)
        h_audio = attended_audio.squeeze(1)
        
        gate = self.synergy_gate(torch.cat([h_text, h_audio], dim=-1))
        feat_fused = gate * h_text + (1.0 - gate) * h_audio

        # 7. 终极判决
        logits = self.final_classifier(feat_fused)
        return logits