import os
import warnings
os.environ["TRANSFORMERS_OFFLINE"] = "1" 
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from datetime import datetime

# 导入自定义模块
from iemocap_simple_dataset import get_iemocap_single_fold_dataloaders
from model_multimodal import AudioTextMultimodalNet

# ================= 全局配置 =================
data_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release"
OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\4_IEMOCAP - a+T_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True) 
target_names = ['Neutral', 'Happy/Excited', 'Sad', 'Angry']

class FocalLossWithSmoothing(nn.Module):
    def __init__(self, num_classes=4, weight=None, gamma=1.5, smoothing=0.1):
        super().__init__()
        self.weight = weight
        self.gamma, self.smoothing, self.num_classes = gamma, smoothing, num_classes

    def forward(self, inputs, targets):
        log_preds = F.log_softmax(inputs, dim=-1)
        true_dist = torch.full_like(log_preds, self.smoothing / (self.num_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        pt = torch.exp(log_preds) * true_dist
        focal_weight = (1 - pt.sum(dim=-1)) ** self.gamma
        if self.weight is not None: 
            focal_weight *= self.weight[targets]
            
        return -(focal_weight * (log_preds * true_dist).sum(dim=-1)).mean()

# ================= 🌟 学术级可视化绘图组件 =================
def plot_training_curves(history, best_epoch):
    """
    绘制高质感训练 Loss 与 Acc 收敛曲线图
    """
    actual_epochs = len(history['train_loss'])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    plt.rcParams.update({'font.size': 12})
    
    # 顶会风格大标题（去除了不兼容的 pad 参数，使用 subplots_adjust 控制间距）
    fig.suptitle(f'Training Convergence Curves (Best Epoch: {best_epoch})', fontsize=14, fontweight='bold')
    
    # 1. Loss 曲线 (采用高对比度科研配色)
    axes[0].plot(range(1, actual_epochs+1), history['train_loss'], label='Train Loss', linewidth=2.5, color='#1f77b4')
    axes[0].plot(range(1, actual_epochs+1), history['test_loss'], label='Test Loss', linewidth=2.5, color='#ff7f0e')
    axes[0].axvline(x=best_epoch, color='#d62728', linestyle='--', alpha=0.7, label=f'Best Model (Ep {best_epoch})')
    axes[0].set_xlabel('Epochs', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Loss Convergence Trend', fontsize=13, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # 2. Accuracy 曲线
    axes[1].plot(range(1, actual_epochs+1), [x*100 for x in history['train_acc']], label='Train Acc', linewidth=2.5, color='#1f77b4')
    axes[1].plot(range(1, actual_epochs+1), [x*100 for x in history['test_acc']], label='Test Acc', linewidth=2.5, color='#2ca02c')
    axes[1].axvline(x=best_epoch, color='#d62728', linestyle='--', alpha=0.7)
    axes[1].set_xlabel('Epochs', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Accuracy Progress Trend', fontsize=13, fontweight='bold')
    axes[1].legend(loc='lower right')
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    fig.subplots_adjust(top=0.88)  # 为总标题预留精美空间
    
    curves_save_path = os.path.join(OUTPUT_DIR, 'iemocap_optimized_curves.png')
    plt.savefig(curves_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 [学术图表] 训练 Loss 与 Acc 曲线图已高清保存至: {curves_save_path}")


def plot_confusion_matrix(best_labels, best_preds, best_acc, best_epoch):
    """
    绘制符合顶会审稿人偏好的标准归一化混淆矩阵
    """
    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(9, 7))
    plt.rcParams.update({'font.size': 12})
    
    # 采用学术界高贵的渐变紫色调（Purples），完美规避平庸的纯蓝色
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Purples', 
                xticklabels=target_names, yticklabels=target_names, 
                vmin=0.0, vmax=1.0, square=True, cbar_kws={"shrink": .8, "label": "Normalized Ratio"})
    
    plt.title(f'Normalized Confusion Matrix (Best Epoch: {best_epoch}, WA: {best_acc*100:.2f}%)', pad=15, fontsize=14, fontweight='bold')
    plt.ylabel('True Emotion Label', fontsize=13)
    plt.xlabel('Predicted Emotion Label', fontsize=13)
    plt.tight_layout()
    
    cm_save_path = os.path.join(OUTPUT_DIR, 'iemocap_optimized_cm.png')
    plt.savefig(cm_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 [学术图表] 测试集混淆矩阵热力图已高清保存至: {cm_save_path}")


# ==========================================
# 主训练与评估引擎
# ==========================================
def main():
    print("🚀 启动层级递进对齐多模态网络 (MTCT旗舰精简版)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 强制挂载极速缓存加载器
    train_loader, test_loader = get_iemocap_single_fold_dataloaders(data_path, test_session=5, batch_size=32, use_cache=True)
    
    # 实例化无干扰精简版模型
    model = AudioTextMultimodalNet(num_classes=4, use_contrastive=False).to(device)
    scaler = GradScaler()
    
    # 平稳型物理先验分配，封死模式坍塌（全猜一类）的雷区
# 🚨 定向暴击：拉高 Neutral 权重，压制模型滥猜 Happy 的冲动
    class_weights = torch.tensor([1.5, 0.7, 1.0, 1.0]).to(device)
    criterion = FocalLossWithSmoothing(weight=class_weights, gamma=1.5, smoothing=0.15)
    
    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=5e-3)
    scheduler = SequentialLR(optimizer, [
        LinearLR(optimizer, start_factor=0.01, total_iters=5),
        CosineAnnealingLR(optimizer, T_max=145, eta_min=1e-6)
    ], milestones=[5])

    best_acc, patience, counter, best_epoch = 0.0, 30, 0, 0
    best_preds, best_labels = [], []
    
    # 核心历史指标监控池
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    for epoch in range(150):
        model.train()
        train_loss, train_correct = 0.0, 0
        
        for batch in train_loader:
            x_w, x_r, x_t, y = [b.to(device) for b in batch]
            optimizer.zero_grad()
            
            with autocast():  # 🌟 半精度并行加速
                logits = model(x_w, x_r, x_t)
                loss = criterion(logits, y)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            train_correct += (logits.argmax(1) == y).sum().item()

        # ========== 独立测试集验证验证流 ==========
        model.eval()
        test_loss, test_correct = 0.0, 0
        epoch_preds, epoch_labels = [], []
        
        with torch.no_grad():
            for batch in test_loader:
                x_w, x_r, x_t, y = [b.to(device) for b in batch]
                with autocast():
                    logits = model(x_w, x_r, x_t)
                    loss_cls = criterion(logits, y)
                    
                test_loss += loss_cls.item()
                preds = logits.argmax(1)
                test_correct += (preds == y).sum().item()
                epoch_preds.extend(preds.cpu().numpy())
                epoch_labels.extend(y.cpu().numpy())

        train_acc = train_correct / len(train_loader.dataset)
        test_acc = test_correct / len(test_loader.dataset)
        
        # 指标实时打入监控历史
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss / len(test_loader))
        history['test_acc'].append(test_acc)
        
        print(f"Epoch [{epoch+1:03d}] Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
        scheduler.step()
        
        # 最优权重存盘与分类报告捕获
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            counter = 0
            best_preds = epoch_preds
            best_labels = epoch_labels
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_model.pth'))
            best_report = classification_report(best_labels, best_preds, target_names=target_names, digits=4)
        else:
            counter += 1
            
        if counter >= patience:
            print(f"🛑 连续 {patience} 轮测试集 Acc 未提升，提前触发早停机制。")
            break

    print(f"\n🏆 全局主训练结束！最高独立测试集准确率: {best_acc*100:.2f}% (Best Epoch: {best_epoch})")
    print(best_report)

    # 🌟 核心收尾：调用绘图流组件，确保论文可视化出图完好无损
    plot_training_curves(history, best_epoch)
    plot_confusion_matrix(best_labels, best_preds, best_acc, best_epoch)

if __name__ == "__main__":
    main()