import torch
import torch.nn as nn
import timm
from transformers import WavLMModel
# ==========================================
# 魔改模块 1：时频双重注意力机制 (CBAM)
# ==========================================
class ChannelAttention(nn.Module):
    """通道注意力：让模型学会聚焦在特定的频率上（治愈高兴和愤怒的混淆）"""
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 1x1 卷积代替全连接层，降低参数量
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    """空间/时间注意力：让模型学会聚焦在情绪爆发的特定时间点"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        # 为了适配 16 通道，把 ratio 降为 4，防止通道被压缩得太狠
        self.ca = ChannelAttention(in_channels, ratio=4) 
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ==========================================
# 主模型：满血版 AudioMobileViT
# ==========================================
class WavLM_MobileViT(nn.Module):
    def __init__(self, num_classes=7):
        super(WavLM_MobileViT, self).__init__()

        # ==========================================
        # 1. 声音理解大脑：WavLM (冻结权重，防显存爆炸)
        # ==========================================
        # 首次运行会自动从 HuggingFace 下载预训练权重
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")
        
        # 🌟 关键：彻底冻结 WavLM，只把它当特征提取器，否则 5060 显卡瞬间 OOM
        for param in self.wavlm.parameters():
            param.requires_grad = False

        # ==========================================
        # 2. 维度缝合桥梁：线性投影层 (Linear Projection)
        # ==========================================
        # WavLM 输出 768 维。我们要把它变成 3通道 * 64高度 = 192
        self.projection = nn.Sequential(
            nn.Linear(768, 192),
            nn.GELU(),
            nn.LayerNorm(192) # 稳定大模型输出的特征方差
        )

        # ==========================================
        # 3. 视觉提纯骨干：MobileViT + CBAM
        # ==========================================
        self.backbone = timm.create_model(
            'mobilevit_xs',
            pretrained=True,  
            in_chans=3,       
            num_classes=num_classes,
            drop_path_rate=0.1 # 适度降低 DropPath 防欠拟合
        )

        # 无缝植入你的 CBAM 时频双重注意力
        original_stem = self.backbone.stem
        self.backbone.stem = nn.Sequential(
            original_stem,           
            CBAM(in_channels=16)     
        )

    def forward(self, x):
        # 输入 x: [Batch, 48000] (原始波形)
        
        # 1. 过 WavLM 提取深层语音表征
        with torch.no_grad(): # 再次确保不计算梯度
            # 输出形状: [Batch, Time_Steps, 768]
            wavlm_out = self.wavlm(x).last_hidden_state
            
        # 2. 线性降维映射
        # 形状变化: [Batch, Time_Steps, 768] -> [Batch, Time_Steps, 192]
        projected = self.projection(wavlm_out)
        
        # 3. 空间重塑 (Reshape into Pseudo-Image)
        batch_size, time_steps, _ = projected.shape
        # 拆解 192 为 3 通道和 64 频段高度
        # 形状变化: [Batch, Time_Steps, 3, 64]
        pseudo_image = projected.view(batch_size, time_steps, 3, 64)
        
        # 调整维度顺序以符合 CNN 习惯: [Batch, Channels, Height, Width]
        # 形状变化: [Batch, 3, 64, Time_Steps]
        pseudo_image = pseudo_image.permute(0, 2, 3, 1)
        
        # 4. 送入 MobileViT 分类
        logits = self.backbone(pseudo_image)
        
        return logits

# ====== 测试代码 ======
if __name__ == "__main__":
    model = WavLM_MobileViT(num_classes=7)
    
    # 模拟输入 16 条长度为 3 秒 (48000 采样点) 的音频
    dummy_waveform = torch.randn(16, 48000)
    output = model(dummy_waveform)
    
    print(f"📥 原始音频输入: {dummy_waveform.shape}")
    print(f"📤 分类结果输出: {output.shape} (期望 [16, 8])")