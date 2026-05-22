import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

# ==========================================
# 1. 基础注意力组件 (CBAM & SEBlock 核心模块)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(combined))


class CBAM(nn.Module):
    def __init__(self, in_channels, ratio=4, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_channels, ratio=ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x)
        return x * weight


# ==========================================
# 2. 跨模态多头交叉注意力引擎 (增强版：自适应温度)
# ==========================================
class AdaptiveCrossAttention(nn.Module):
    """可学习的温度系数交叉注意力"""
    def __init__(self, dim, num_heads=8, dropout=0.3):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        
        # 🌟 可学习温度参数：自适应调节注意力锐度
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, q_in, kv_in):
        B, C = q_in.shape
        q = self.q(q_in).view(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(kv_in).view(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(kv_in).view(B, 1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        # 🌟 自适应温度调节
        attn = attn / self.temperature
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)
        return self.proj_drop(self.proj(x)).squeeze(1)


# ==========================================
# 3. 多尺度时序信息捕获模块
# ==========================================
class MultiScaleTemporalConv(nn.Module):
    """多尺度时序特征增强，解决MobileViT时序感受野局限"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 多尺度卷积核
        mid_channels = out_channels // 3
        
        self.conv_s = nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.conv_m = nn.Conv1d(in_channels, mid_channels, kernel_size=5, padding=2)
        self.conv_l = nn.Conv1d(in_channels, out_channels - 2*mid_channels, kernel_size=7, padding=3)
        
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.GELU()
        )
        
        # 残差连接
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        # x: [B, C, T] 时序特征
        residual = self.residual(x)
        
        feat_s = self.conv_s(x)
        feat_m = self.conv_m(x)
        feat_l = self.conv_l(x)
        
        multi_scale = torch.cat([feat_s, feat_m, feat_l], dim=1)
        out = self.fusion(multi_scale)
        
        return out + residual


# ==========================================
# 🌟 3. 核心创新点：多分支物理意义解耦 Stem 架构
# ==========================================
class SingleBranchStem(nn.Module):
    """单通道频谱边缘特征提取子流"""
    def __init__(self, in_channels=1, out_channels=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )
        self.cbam = CBAM(out_channels)

    def forward(self, x):
        return self.cbam(self.conv(x))


class MultiBranchAcousticStem(nn.Module):
    """
    三分支物理意义解耦组件：
    分离 Log-Mel、Delta、Delta-Delta 物理图层，独立学习其固有的声学动力学边缘特征。
    """
    def __init__(self, out_channels=16):
        super().__init__()
        self.branch_mel = SingleBranchStem(in_channels=1, out_channels=out_channels)
        self.branch_delta = SingleBranchStem(in_channels=1, out_channels=out_channels)
        self.branch_delta2 = SingleBranchStem(in_channels=1, out_channels=out_channels)
        
        # 🌟 可解释性科研埋点：可学习的时频通道贡献度权重
        self.branch_weights = nn.Parameter(torch.tensor([1.0, 0.5, 0.2]))

    def forward(self, x):
        x_mel = x[:, 0:1, :, :]
        x_d1  = x[:, 1:2, :, :]
        x_d2  = x[:, 2:3, :, :]

        feat_mel = self.branch_mel(x_mel)
        feat_d1  = self.branch_delta(x_d1)
        feat_d2  = self.branch_delta2(x_d2)

        normalized_weights = F.softmax(self.branch_weights, dim=0)
        
        out_fused = (normalized_weights[0] * feat_mel + 
                     normalized_weights[1] * feat_d1 + 
                     normalized_weights[2] * feat_d2)
        return out_fused


# ==========================================
# 4. 文本子网络分支 (基于 MobileBERT 特征)
# ==========================================
class MobileBERTTextBranch(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256):
        super(MobileBERTTextBranch, self).__init__()
        self.text_proj = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )

    def forward(self, x_text):
        return self.text_proj(x_text)


# ==========================================
# 🌟 5. 层次化多粒度融合模块 (替代一次性拼接)
# ==========================================
class HierarchicalFusion(nn.Module):
    """三阶段渐进融合：浅层边缘→中层语义→高层决策"""
    def __init__(self, dim=256):
        super().__init__()
        # 阶段1: 浅层特征交互
        self.stage1_fusion = nn.Sequential(
            nn.Linear(dim*2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.2)
        )
        
        # 阶段2: 中层语义对齐 (使用自适应温度交叉注意力)
        self.stage2_cross = AdaptiveCrossAttention(dim=dim, num_heads=4, dropout=0.2)
        
        # 阶段3: 高层决策融合
        self.stage3_gate = nn.Sequential(
            nn.Linear(dim*2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )
        
        # 最终精炼
        self.final_refine = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )
    
    def forward(self, audio_feat, text_feat):
        # 阶段1: 浅层直接交互
        shallow_fusion = self.stage1_fusion(torch.cat([audio_feat, text_feat], dim=-1))
        
        # 阶段2: 交叉注意力精炼
        mid_refined = self.stage2_cross(q_in=shallow_fusion, kv_in=text_feat)
        
        # 阶段3: 自适应门控
        gate_input = torch.cat([mid_refined, text_feat], dim=-1)
        gate = self.stage3_gate(gate_input)
        
        # 门控融合
        fused = gate * mid_refined + (1 - gate) * text_feat
        
        # 最终精炼
        final = self.final_refine(fused)
        
        return final


# ==========================================
# 🌟 6. 对比学习预训练模块 (SimCLR风格)
# ==========================================
class ContrastiveLearningModule(nn.Module):
    """对比学习辅助任务，用于预训练和联合训练"""
    def __init__(self, feature_dim=256, projection_dim=128, temperature=0.07):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        )
        self.temperature = temperature
        
    def forward(self, features, labels=None):
        """
        features: [batch, feature_dim] 音频或文本特征
        labels: [batch] 情感标签，用于构建正样本对
        """
        # 投影到对比空间
        projections = F.normalize(self.projector(features), dim=1)
        
        if labels is not None and self.training:
            return self.contrastive_loss(projections, labels)
        else:
            return projections
    
    def contrastive_loss(self, features, labels):
        """基于情感标签的监督对比学习"""
        batch_size = features.shape[0]
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 构建正负样本掩码
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        
        # 移除自身
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size).to(features.device)
        mask = mask * logits_mask
        
        # 计算对比损失
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        
        # 计算正样本对的平均log概率
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
        
        # 损失
        loss = -mean_log_prob_pos.mean()
        
        return loss


# ==========================================
# 👑 7. 终极多模态视听层级交叉注意力网络 (整合所有优化)
# ==========================================
class AudioTextMultimodalNet(nn.Module):
    def __init__(self, num_classes=4, use_contrastive=True):
        super(AudioTextMultimodalNet, self).__init__()
        
        self.use_contrastive = use_contrastive

        # ------------------------------------------
        # 7.1 听觉子网：语音语义流 (WavLM) + 多尺度时序
        # ------------------------------------------
        self.semantic_branch = nn.Sequential(
            nn.Dropout(0.5),
            nn.Conv1d(768, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1)  # -> [Batch, 256]
        )
        
        # 🌟 新增：多尺度时序增强
        self.temporal_enhance = MultiScaleTemporalConv(256, 256)

        # ------------------------------------------
        # 7.2 听觉子网：声学流 (MobileViT + 解耦 Stem)
        # ------------------------------------------
        self.acoustic_backbone = timm.create_model(
            'mobilevit_xs',
            pretrained=True,
            in_chans=3,
            num_classes=0,
            drop_path_rate=0.2
        )

        # 替换Stem为多分支解耦声学Stem
        self.acoustic_backbone.stem = MultiBranchAcousticStem(out_channels=16)

        self.acoustic_se = SEBlock(channels=384, reduction=16)
        self.acoustic_proj = nn.Sequential(
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        # ------------------------------------------
        # 7.3 非对称冻结策略
        # ------------------------------------------
        freeze_layers = ['stages.2', 'stages.3', 'stages.4']
        for name, param in self.acoustic_backbone.named_parameters():
            if any(fl in name for fl in freeze_layers):
                param.requires_grad = False

        # ------------------------------------------
        # 7.4 第一层级注意力：音频内部博弈 (使用自适应温度)
        # ------------------------------------------
        self.audio_cross_attn = AdaptiveCrossAttention(dim=256, num_heads=8, dropout=0.3)
        
        self.audio_summary_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU()
        )

        # ------------------------------------------
        # 7.5 文本子网：自然语言流 (MobileBERT)
        # ------------------------------------------
        self.text_branch = MobileBERTTextBranch(input_dim=512, hidden_dim=256)

        # ------------------------------------------
        # 7.6 第二层级注意力：跨模态视听博弈 (使用自适应温度)
        # ------------------------------------------
        self.multimodal_cross_attn = AdaptiveCrossAttention(dim=256, num_heads=8, dropout=0.3)

        # ------------------------------------------
        # 🌟 7.7 层次化多粒度融合 (替代原始的GMU)
        # ------------------------------------------
        self.hierarchical_fusion = HierarchicalFusion(dim=256)

        # ------------------------------------------
        # 🌟 7.8 对比学习模块
        # ------------------------------------------
        if self.use_contrastive:
            self.contrastive_module = ContrastiveLearningModule(
                feature_dim=256, 
                projection_dim=128, 
                temperature=0.07
            )
            # 音频和文本的对比投影
            self.audio_contrastive_proj = nn.Linear(256, 256)
            self.text_contrastive_proj = nn.Linear(256, 256)

        # ------------------------------------------
        # 7.9 最终多模态铁血正则化分类头
        # ------------------------------------------
        self.final_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.65),
            nn.Linear(128, num_classes)
        )
        
        # ------------------------------------------
        # 7.10 模态Dropout配置参数
        # ------------------------------------------
        self.text_dropout_prob = 0.15
        self.audio_dropout_prob = 0.10

    def forward(self, x_wavlm, x_rgb, x_text, labels=None):
        """
        前向传播
        Args:
            x_wavlm: WavLM特征 [B, 768, T]
            x_rgb: 声学频谱图 [B, 3, H, W]
            x_text: MobileBERT文本特征 [B, 512]
            labels: 情感标签 [B] (用于对比学习)
        Returns:
            训练时: (logits, contrastive_loss)
            推理时: logits
        """
        # 1. 音频语义流特征提取 + 多尺度时序增强
        feat_semantic = self.semantic_branch(x_wavlm)  # [B, 256, 1]
        feat_semantic = feat_semantic.squeeze(-1)  # [B, 256]
        
        # 🌟 多尺度时序增强 (需要先扩展维度)
        feat_semantic_temp = feat_semantic.unsqueeze(-1).expand(-1, -1, 4)  # 模拟时序维度
        feat_semantic_enhanced = self.temporal_enhance(feat_semantic_temp)  # [B, 256, 4]
        feat_semantic = feat_semantic_enhanced.mean(dim=-1)  # 全局池化回 [B, 256]
        
        # 2. 音频声学流特征提取
        feat_acoustic = self.acoustic_backbone(x_rgb)  # [B, 384]
        feat_acoustic = self.acoustic_proj(self.acoustic_se(feat_acoustic))  # [B, 256]
        
        # 3. 第一层级：音频内部交叉注意力
        attended_acoustic = self.audio_cross_attn(q_in=feat_semantic, kv_in=feat_acoustic)
        feat_audio_summary = self.audio_summary_proj(
            torch.cat([feat_semantic, attended_acoustic], dim=1)
        )  # [B, 256]

        # 4. 文本流特征提取
        feat_text = self.text_branch(x_text)  # [B, 256]

        # ------------------------------------------
        # 模态级随机丢弃 (仅训练时)
        # ------------------------------------------
        contrastive_features = {}
        
        if self.training:
            rand_val = torch.rand(1).item()
            
            if rand_val < self.text_dropout_prob:
                # 屏蔽文本
                feat_text_original = feat_text.clone()
                feat_text = torch.zeros_like(feat_text)
                text_active = False
                audio_active = True
                contrastive_features['audio'] = feat_audio_summary
            elif rand_val < self.text_dropout_prob + self.audio_dropout_prob:
                # 屏蔽音频
                feat_audio_original = feat_audio_summary.clone()
                feat_audio_summary = torch.zeros_like(feat_audio_summary)
                text_active = True
                audio_active = False
                contrastive_features['text'] = feat_text
            else:
                text_active = True
                audio_active = True
                contrastive_features['audio'] = feat_audio_summary
                contrastive_features['text'] = feat_text
        else:
            text_active = True
            audio_active = True

        # 5. 第二层级：跨模态审视
        attended_audio = self.multimodal_cross_attn(
            q_in=feat_text, 
            kv_in=feat_audio_summary
        )

        # 🌟 6. 层次化多粒度融合 (替代原始拼接)
        feat_fused = self.hierarchical_fusion(attended_audio, feat_text)

        # 7. 最终分类
        logits = self.final_classifier(feat_fused)
        
        # ------------------------------------------
        # 对比学习损失计算
        # ------------------------------------------
        if self.use_contrastive and self.training and labels is not None:
            contrastive_loss = 0
            count = 0
            
            # 音频对比损失
            if 'audio' in contrastive_features:
                audio_contrastive = self.audio_contrastive_proj(contrastive_features['audio'])
                contrastive_loss += self.contrastive_module(audio_contrastive, labels)
                count += 1
            
            # 文本对比损失
            if 'text' in contrastive_features:
                text_contrastive = self.text_contrastive_proj(contrastive_features['text'])
                contrastive_loss += self.contrastive_module(text_contrastive, labels)
                count += 1
            
            if count > 0:
                contrastive_loss = contrastive_loss / count
                return logits, contrastive_loss
        
        return logits
    
    def get_attention_weights(self):
        """获取可解释性权重"""
        weights = {
            'branch_weights': F.softmax(self.acoustic_backbone.stem.branch_weights, dim=0).detach().cpu(),
            'attention_temperature_audio': self.audio_cross_attn.temperature.item(),
            'attention_temperature_cross': self.multimodal_cross_attn.temperature.item(),
        }
        return weights


# ==========================================
# 8. 训练辅助函数
# ==========================================
class ContrastiveTrainer:
    """带对比学习的训练器"""
    def __init__(self, model, classification_weight=1.0, contrastive_weight=0.1):
        self.model = model
        self.classification_weight = classification_weight
        self.contrastive_weight = contrastive_weight
        
    def train_step(self, batch, optimizer, criterion):
        self.model.train()
        x_wavlm, x_rgb, x_text, y = batch
        
        optimizer.zero_grad()
        
        # 前向传播
        if self.model.use_contrastive:
            logits, contrastive_loss = self.model(x_wavlm, x_rgb, x_text, labels=y)
            classification_loss = criterion(logits, y)
            
            # 总损失
            total_loss = (self.classification_weight * classification_loss + 
                         self.contrastive_weight * contrastive_loss)
        else:
            logits = self.model(x_wavlm, x_rgb, x_text)
            classification_loss = criterion(logits, y)
            total_loss = classification_loss
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        
        return {
            'loss': total_loss.item(),
            'cls_loss': classification_loss.item(),
            'contrastive_loss': contrastive_loss.item() if self.model.use_contrastive else 0
        }
    
    def validate_step(self, batch):
        self.model.eval()
        x_wavlm, x_rgb, x_text, y = batch
        
        with torch.no_grad():
            logits = self.model(x_wavlm, x_rgb, x_text)
            predictions = logits.argmax(dim=1)
            accuracy = (predictions == y).float().mean()
        
        return predictions, accuracy, logits


# ==========================================
# 9. 使用示例
# ==========================================
def create_optimized_model(num_classes=4, use_contrastive=True):
    """创建优化后的模型"""
    model = AudioTextMultimodalNet(num_classes=num_classes, use_contrastive=use_contrastive)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"模型创建成功!")
    print(f"总参数量: {total_params/1e6:.2f}M")
    print(f"可训练参数量: {trainable_params/1e6:.2f}M")
    print(f"使用对比学习: {use_contrastive}")
    
    return model


# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = create_optimized_model(num_classes=4, use_contrastive=True)
    
    # 模拟输入
    batch_size = 4
    x_wavlm = torch.randn(batch_size, 768, 100)  # WavLM特征
    x_rgb = torch.randn(batch_size, 3, 128, 128)  # 声学频谱图
    x_text = torch.randn(batch_size, 512)  # MobileBERT特征
    labels = torch.randint(0, 4, (batch_size,))  # 情感标签
    
    # 训练模式测试
    model.train()
    if model.use_contrastive:
        logits, contrastive_loss = model(x_wavlm, x_rgb, x_text, labels)
        print(f"训练模式 - Logits形状: {logits.shape}, 对比损失: {contrastive_loss.item():.4f}")
    else:
        logits = model(x_wavlm, x_rgb, x_text)
        print(f"训练模式 - Logits形状: {logits.shape}")
    
    # 推理模式测试
    model.eval()
    with torch.no_grad():
        logits = model(x_wavlm, x_rgb, x_text)
        print(f"推理模式 - Logits形状: {logits.shape}")
    
    # 获取可解释性权重
    weights = model.get_attention_weights()
    print(f"分支权重: {weights['branch_weights']}")
    print(f"注意力温度参数: 音频={weights['attention_temperature_audio']:.3f}, 跨模态={weights['attention_temperature_cross']:.3f}")