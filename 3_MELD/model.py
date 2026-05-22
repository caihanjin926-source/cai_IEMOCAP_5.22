import torch
import torch.nn as nn
import timm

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
class AudioMobileViT(nn.Module):
    def __init__(self, num_classes=7):
        super(AudioMobileViT, self).__init__()

        # 🌟 魔改 2：直接通过 timm 参数开启 DropPath (随机深度)，防过拟合神器
        self.backbone = timm.create_model(
            'mobilevit_xs',
            pretrained=True,  
            in_chans=3,       
            num_classes=num_classes,
            drop_path_rate=0.2 # <--- 20% 概率随机丢弃深层模块，强迫浅层特征更鲁棒
        )

        # 🌟 魔改 3：将 CBAM 无缝植入 MobileViT 的浅层 (Stem)
        # timm 的 mobilevit_xs 初始 stem 输出通道数刚好是 16
        original_stem = self.backbone.stem
        self.backbone.stem = nn.Sequential(
            original_stem,           # 先经过原来的卷积层提取基础纹理
            CBAM(in_channels=16)     # 然后立刻用 CBAM 进行时频双重过滤
        )

    def forward(self, x):
        return self.backbone(x)


