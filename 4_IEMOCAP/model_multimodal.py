import torch
import torch.nn as nn
from model_fusion import DualBranchFusionNet, CrossAttention # 导入你之前的音频双分支网络和注意力模块

# ==========================================
# 1. 文本分支提取器 (Text Branch)
# ==========================================
class TextBranch(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256):
        """
        假设你已经用 RoBERTa/BERT 将文本离线提取为了 768 维的句子级特征向量 (如 [CLS] token)
        """
        super(TextBranch, self).__init__()
        self.text_proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )

    def forward(self, x_text):
        # x_text 形状: [Batch, 768]
        return self.text_proj(x_text) # 输出: [Batch, 256]

# ==========================================
# 2. 终极多模态网络 (Audio-Text Multimodal Net)
# ==========================================
class AudioTextMultimodalNet(nn.Module):
    def __init__(self, num_classes=4):
        super(AudioTextMultimodalNet, self).__init__()
        
        # ------------------------------------------
        # 模块 1：音频特征提取器 (复用并魔改之前的网络)
        # ------------------------------------------
        self.audio_extractor = DualBranchFusionNet(num_classes=num_classes)
        
        # 🚨 核心魔改：砍掉之前的最终分类头，只要前面的特征
        # 原本的 classifier 是 Sequential(Linear(512, 128), BatchNorm, GELU, Dropout, Linear(128, 4))
        # 我们截取到 GELU 之前，也就是让它输出一个 128 维的高级音频特征
        self.audio_extractor.classifier = nn.Sequential(
            *list(self.audio_extractor.classifier.children())[:3] 
        )
        
        # 将 128 维的音频特征映射到 256 维，与文本对齐
        self.audio_proj = nn.Linear(128, 256)

        # ------------------------------------------
        # 模块 2：文本特征提取器
        # ------------------------------------------
        self.text_extractor = TextBranch(input_dim=768, hidden_dim=256)

        # ------------------------------------------
        # 模块 3：跨模态交叉注意力 (Text-Audio Cross-Attention)
        # ------------------------------------------
        # 逻辑：以文本(语义)为 Query，去音频(语气)中寻找对应的 Key/Value
        self.multimodal_attn = CrossAttention(dim=256, num_heads=8)

        # ------------------------------------------
        # 模块 4：终极多模态分类头
        # ------------------------------------------
        # 融合维度：256(文本) + 256(注意力调制后的音频) = 512
        self.final_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.6), # 强力防过拟合
            nn.Linear(256, num_classes)
        )

    def forward(self, x_wavlm, x_rgb, x_text):
        # 1. 提取音频巨型特征 -> [Batch, 128] -> 映射到 [Batch, 256]
        feat_audio = self.audio_extractor(x_wavlm, x_rgb)
        feat_audio = self.audio_proj(feat_audio)

        # 2. 提取文本特征 -> [Batch, 256]
        feat_text = self.text_extractor(x_text)

        # 3. 多模态交互：让文本去审视音频
        # "这句话说是很开心(Text)，让我去听听语气里有没有笑声(Audio)"
        attended_audio = self.multimodal_attn(q_in=feat_text, kv_in=feat_audio)

        # 4. 晚期融合与分类
        feat_multimodal = torch.cat([feat_text, attended_audio], dim=1)
        logits = self.final_classifier(feat_multimodal)
        
        return logits