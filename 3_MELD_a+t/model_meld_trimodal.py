import torch
import torch.nn as nn
import torchaudio
import timm
from transformers import WavLMModel, AutoModel

# 沿用我们经过千锤百炼的注意力组件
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

# ==================================================
# 🌟 MELD 满血版三模态交叉融合网络 (Text + WavLM + MobileViT)
# ==================================================
class MELDTrimodalNet(nn.Module):
    def __init__(self, num_classes=7, text_model_name="roberta-base"):
        super().__init__()

        # ------------------------------------------
        # 📖 模态一：文本语义流 (RoBERTa) - 绝对核心
        # ------------------------------------------
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        # RoBERTa 最后 4 层可训 — 预训练更充分，允许更多层参与微调
        for name, param in self.text_encoder.named_parameters():
            if any(f"encoder.layer.{i}." in name for i in range(8, 12)):
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.text_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.5)
        )

        # ------------------------------------------
        # 🧠 模态二：声学上下文/韵律流 (WavLM)
        # ------------------------------------------
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        # 仅解冻最后 2 层 —— 顶层编码更偏语义/副语言韵律，与情感最相关
        for name, param in self.wavlm.named_parameters():
            if any(f"encoder.layers.{i}." in name for i in range(10, 12)):
                param.requires_grad = True
            else:
                param.requires_grad = False

        self.semantic_proj = nn.Sequential(
            nn.Conv1d(768, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.5)
        )

        # ------------------------------------------
        # 👂 模态三：声学时频图像流 (MobileViT)
        # ------------------------------------------
        self.mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_mels=64, n_fft=1024, hop_length=256)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=20)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=50)
        
        self.acoustic_backbone = timm.create_model('mobilevit_xs', pretrained=True, in_chans=3, num_classes=256, drop_path_rate=0.2)
        
        original_stem = self.acoustic_backbone.stem
        self.acoustic_backbone.stem = nn.Sequential(original_stem, CBAM(in_channels=16))
        
        frozen_layers = ['stem', 'stages.0', 'stages.1', 'stages.2']
        for name, param in self.acoustic_backbone.named_parameters():
            if any(fl in name for fl in frozen_layers):
                param.requires_grad = False
                
        self.se_block = SEBlock(channel=256)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # ------------------------------------------
        # ⚛️ 终极融合中枢：以 Text 为锚点的 Cross-Attention
        # ------------------------------------------
        # 强行用文本特征去定向检索声音特征
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True, dropout=0.5)

        # 分类头：轻量化 —— 小数据集上参数越少泛化越好
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, waveform, input_ids, attention_mask, return_features=False):
        # ====================
        # 1. 文本语义流 — mean pooling 比 pooler_output 包含更细粒度语义
        # ====================
        bert_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        t_raw = (bert_out.last_hidden_state * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        t_feat = self.text_proj(t_raw)                               # [B, 256]

        # ====================
        # 2. WavLM 细粒度韵律流
        # ====================
        wavlm_out = self.wavlm(waveform).last_hidden_state            # [B, T_w, 768]
        s_seq = self.semantic_proj(wavlm_out.transpose(1, 2))         # [B, 256, T_w]
        s_feat = s_seq.mean(dim=-1)                                   # [B, 256]

        # ====================
        # 3. MobileViT 声学时频图像流
        # ====================
        mel = self.mel_transform(waveform)
        log_mel = torch.log(mel + 1e-6)

        if self.training:
            log_mel = self.time_mask(self.freq_mask(log_mel))

        delta = torchaudio.functional.compute_deltas(log_mel)
        delta2 = torchaudio.functional.compute_deltas(delta)

        rgb = torch.stack([log_mel, delta, delta2], dim=1)
        rgb = (rgb - rgb.amin(dim=[-1, -2], keepdim=True)) / (
            rgb.amax(dim=[-1, -2], keepdim=True) - rgb.amin(dim=[-1, -2], keepdim=True) + 1e-5)
        rgb = (rgb - self.mean) / self.std

        a_feat = self.acoustic_backbone(rgb)
        a_feat = self.se_block(a_feat)       # [B, 256]

        # ====================
        # 4. Cross-Attention: 文本查询联合声学空间
        # ====================
        s_seq_t = s_seq.transpose(1, 2)                             # [B, T_w, 256]
        a_token = a_feat.unsqueeze(1)                               # [B, 1, 256]
        audio_kv = torch.cat([s_seq_t, a_token], dim=1)            # [B, T_w+1, 256]

        query = t_feat.unsqueeze(1)                                 # [B, 1, 256]
        attn_out, _ = self.cross_attn(query, audio_kv, audio_kv)   # [B, 1, 256]
        attn_out = attn_out.squeeze(1)                              # [B, 256]

        # ====================
        # 5. 融合 + 分类
        # ====================
        fused = torch.cat([t_feat, s_feat, a_feat, attn_out], dim=1)  # [B, 1024]
        logits = self.classifier(fused)

        if return_features:
            return logits, fused
        return logits


# ==================================================
# 🌟 MELD 双模态精简版 (BERT + WavLM) — 去掉冗余的 MobileViT
# ==================================================
class MELDBimodalNet(nn.Module):
    """仅用文本(BERT) + 语音(WavLM)两路信号，参数更少、泛化更好"""
    def __init__(self, num_classes=7, text_model_name="roberta-base"):
        super().__init__()

        # --- 文本: RoBERTa ---
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        for name, param in self.text_encoder.named_parameters():
            if any(f"encoder.layer.{i}." in name for i in range(8)):
                param.requires_grad = False
            else:
                param.requires_grad = True

        self.text_proj = nn.Sequential(
            nn.Linear(768, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.4)
        )

        # --- 语音: WavLM ---
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        for name, param in self.wavlm.named_parameters():
            if any(f"encoder.layers.{i}." in name for i in range(8, 12)):
                param.requires_grad = True
            else:
                param.requires_grad = False

        # 保留时序用于 cross-attention
        self.speech_proj = nn.Sequential(
            nn.Conv1d(768, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        # --- Cross-Attention: 文本 → 语音时序 ---
        self.cross_attn = nn.MultiheadAttention(embed_dim=256, num_heads=8, batch_first=True, dropout=0.25)

        # --- 分类头 ---
        self.classifier = nn.Sequential(
            nn.Linear(256 + 256, 384),
            nn.BatchNorm1d(384),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(384, num_classes)
        )

    def forward(self, waveform, input_ids, attention_mask):
        # 1. 文本特征
        bert_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        t_feat = self.text_proj(bert_out.pooler_output)           # [B, 256]

        # 2. 语音时序特征
        wavlm_out = self.wavlm(waveform).last_hidden_state        # [B, T, 768]
        s_seq = self.speech_proj(wavlm_out.transpose(1, 2))      # [B, 256, T]

        # 3. Cross-Attention: 文本查询语音的每个时间帧
        query = t_feat.unsqueeze(1)           # [B, 1, 256]
        key = s_seq.transpose(1, 2)           # [B, T, 256]
        value = s_seq.transpose(1, 2)         # [B, T, 256]

        attn_out, _ = self.cross_attn(query, key, value)
        attn_out = attn_out.squeeze(1)        # [B, 256]

        # 4. 融合: 文本 + 注意力输出（注意力输出已经包含了语音信息）
        fused = torch.cat([t_feat, attn_out], dim=1)  # [B, 512]
        logits = self.classifier(fused)

        return logits