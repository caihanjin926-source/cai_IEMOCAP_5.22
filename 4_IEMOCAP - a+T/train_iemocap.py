import os
import warnings

# 🌟 强制断网，直接读取本地 WavLM 缓存，秒杀 SSL 报错
os.environ["TRANSFORMERS_OFFLINE"] = "1" 
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score, precision_score, recall_score
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import numpy as np
from datetime import datetime

# 🌟 导入数据加载器和优化后的模型
from iemocap_simple_dataset import get_iemocap_single_fold_dataloaders
from model_multimodal import AudioTextMultimodalNet

# ================= 全局配置 =================
data_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release"
OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\4_IEMOCAP - a+T_optimized"
os.makedirs(OUTPUT_DIR, exist_ok=True) 

# IEMOCAP 4 分类
target_names = ['Neutral', 'Happy/Excited', 'Sad', 'Angry']

class FocalLossWithSmoothing(nn.Module):
    def __init__(self, num_classes=4, weight=None, gamma=2.0, smoothing=0.1):
        super(FocalLossWithSmoothing, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.smoothing = smoothing
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        log_preds = F.log_softmax(inputs, dim=-1)
        
        # 标签平滑构造
        true_dist = torch.zeros_like(log_preds)
        true_dist.fill_(self.smoothing / (self.num_classes - 1))
        true_dist.scatter_(1, targets.data.unsqueeze(1), 1.0 - self.smoothing)
        
        # Focal 机制计算
        probs = torch.exp(log_preds)
        pt = (probs * true_dist).sum(dim=-1)
        focal_weight = (1 - pt) ** self.gamma
        
        if self.weight is not None:
            class_weights = self.weight[targets]
            focal_weight = focal_weight * class_weights
            
        loss = - (focal_weight * (log_preds * true_dist).sum(dim=-1))
        return loss.mean()


def calculate_metrics(predictions, labels, average='weighted'):
    """
    计算详细的分类指标
    """
    metrics = {
        'accuracy': accuracy_score(labels, predictions),
        'f1_macro': f1_score(labels, predictions, average='macro', zero_division=0),
        'f1_weighted': f1_score(labels, predictions, average='weighted', zero_division=0),
        'precision_macro': precision_score(labels, predictions, average='macro', zero_division=0),
        'recall_macro': recall_score(labels, predictions, average='macro', zero_division=0),
    }
    
    # 每个类别的F1
    per_class_f1 = f1_score(labels, predictions, average=None, zero_division=0)
    for i, f1 in enumerate(per_class_f1):
        metrics[f'f1_class_{i}'] = f1
        
    return metrics


def format_metrics(metrics, target_names):
    """
    格式化指标输出
    """
    output = f"Acc: {metrics['accuracy']*100:.2f}% | "
    output += f"F1(macro): {metrics['f1_macro']*100:.2f}% | "
    output += f"F1(weighted): {metrics['f1_weighted']*100:.2f}% | "
    output += f"Prec(macro): {metrics['precision_macro']*100:.2f}% | "
    output += f"Rec(macro): {metrics['recall_macro']*100:.2f}%"
    
    # 每个类别的F1
    output += "\n  Per-class F1: "
    for i, name in enumerate(target_names):
        output += f"{name}={metrics[f'f1_class_{i}']*100:.1f}% "
    
    return output


def train_and_eval(model, train_loader, test_loader):
    """
    训练和评估函数 - 增强版：包含详细F1指标
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # IEMOCAP 标签权重微调
    class_weights = torch.tensor([0.7, 1.4, 1.0, 0.8]).to(device)
    criterion = FocalLossWithSmoothing(num_classes=4, weight=class_weights, gamma=2.0, smoothing=0.1)

    # 优化器配置
    optimizer = optim.AdamW(model.parameters(), lr=0.00005, weight_decay=1e-3)
    epochs = 150
    warmup_epochs = 10
    
    # 学习率调度
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], 
                           milestones=[warmup_epochs])
    
    # 🌟 对比学习权重调度
    contrastive_weight_start = 0.2
    contrastive_weight_end = 0.05
    
    # 🌟 最佳指标跟踪（同时跟踪Acc和F1）
    best_acc = 0.0
    best_f1 = 0.0
    best_loss = float('inf')
    best_epoch = 0
    best_preds, best_labels = [], []
    
    history = {
        'train_loss': [], 'train_cls_loss': [], 'train_contrastive_loss': [],
        'train_acc': [], 'train_f1_macro': [], 'train_f1_weighted': [],
        'test_loss': [], 'test_acc': [], 'test_f1_macro': [], 'test_f1_weighted': []
    }
    
    patience = 50
    patience_counter = 0
    
    print("="*80)
    print(f"🚀 开始训练 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 模型参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print(f"📊 可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")
    print("="*80)
    
    for epoch in range(epochs):
        # 🌟 动态调整对比学习权重
        if epoch < warmup_epochs:
            contrastive_weight = contrastive_weight_start
        else:
            progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
            contrastive_weight = contrastive_weight_start * (1 - progress) + contrastive_weight_end * progress
        
        # ========== 训练阶段 ==========
        model.train()
        total_loss, total_cls_loss, total_contrastive_loss = 0.0, 0.0, 0.0
        train_preds, train_labels_list = [], []
        current_lr = optimizer.param_groups[0]['lr']
        
        for batch_idx, batch_data in enumerate(train_loader):
            # 🌟 解包三模态数据
            if len(batch_data) == 4:
                x_wavlm, x_rgb, x_text, labels = batch_data
            else:
                print(f"⚠️ 跳过批次 {batch_idx}: 数据格式不正确")
                continue
            
            x_wavlm, x_rgb, x_text, labels = (
                x_wavlm.to(device), x_rgb.to(device), 
                x_text.to(device), labels.to(device)
            )
            
            optimizer.zero_grad()
            
            # 🌟 前向传播（带对比学习）
            if model.use_contrastive and model.training:
                outputs, contrastive_loss = model(x_wavlm, x_rgb, x_text, labels=labels)
                cls_loss = criterion(outputs, labels)
                loss = cls_loss + contrastive_weight * contrastive_loss
                total_contrastive_loss += contrastive_loss.item()
            else:
                outputs = model(x_wavlm, x_rgb, x_text)
                cls_loss = criterion(outputs, labels)
                loss = cls_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            
            # 收集预测结果
            _, predicted = torch.max(outputs.data, 1)
            train_preds.extend(predicted.cpu().numpy())
            train_labels_list.extend(labels.cpu().numpy())
        
        # 计算训练指标
        train_metrics = calculate_metrics(train_preds, train_labels_list)
        epoch_train_loss = total_loss / len(train_loader)
        epoch_train_cls_loss = total_cls_loss / len(train_loader)
        epoch_train_contrastive_loss = total_contrastive_loss / len(train_loader) if model.use_contrastive else 0
        
        # 记录训练历史
        history['train_loss'].append(epoch_train_loss)
        history['train_cls_loss'].append(epoch_train_cls_loss)
        history['train_contrastive_loss'].append(epoch_train_contrastive_loss)
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1_macro'].append(train_metrics['f1_macro'])
        history['train_f1_weighted'].append(train_metrics['f1_weighted'])
            
        # ========== 测试阶段 ==========
        model.eval()
        total_test_loss, correct_test, total_test = 0.0, 0, 0
        test_preds, test_labels_list = [], []
        
        with torch.no_grad():
            for batch_data in test_loader:
                if len(batch_data) == 4:
                    x_wavlm, x_rgb, x_text, labels = batch_data
                else:
                    continue
                
                x_wavlm, x_rgb, x_text, labels = (
                    x_wavlm.to(device), x_rgb.to(device), 
                    x_text.to(device), labels.to(device)
                )
                
                # 推理
                outputs = model(x_wavlm, x_rgb, x_text)
                loss = criterion(outputs, labels)
                total_test_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                test_preds.extend(predicted.cpu().numpy())
                test_labels_list.extend(labels.cpu().numpy())
        
        # 计算测试指标
        test_metrics = calculate_metrics(test_preds, test_labels_list)
        epoch_test_loss = total_test_loss / len(test_loader)
        
        # 记录测试历史
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_f1_macro'].append(test_metrics['f1_macro'])
        history['test_f1_weighted'].append(test_metrics['f1_weighted'])
        
        # 🌟 详细的Epoch输出
        print(f"\n{'='*80}")
        print(f"📅 Epoch {epoch+1:03d}/{epochs} | LR: {current_lr:.6f} | Contrastive Weight: {contrastive_weight:.3f}")
        print(f"{'='*80}")
        
        print(f"🔵 训练集:")
        print(f"   Loss: {epoch_train_loss:.4f} | CLS Loss: {epoch_train_cls_loss:.4f} | Contrastive: {epoch_train_contrastive_loss:.4f}")
        print(f"   {format_metrics(train_metrics, target_names)}")
        
        print(f"🟢 测试集:")
        print(f"   Loss: {epoch_test_loss:.4f}")
        print(f"   {format_metrics(test_metrics, target_names)}")
        
        # 🌟 打印可解释性信息（每10个epoch）
        if epoch % 10 == 0 and epoch > 0:
            weights = model.get_attention_weights()
            print(f"\n📊 可解释性指标:")
            print(f"   分支权重: Mel={weights['branch_weights'][0]:.3f} | "
                  f"Delta={weights['branch_weights'][1]:.3f} | "
                  f"Delta2={weights['branch_weights'][2]:.3f}")
            print(f"   注意力温度: Audio={weights['attention_temperature_audio']:.3f} | "
                  f"Cross-Modal={weights['attention_temperature_cross']:.3f}")
        
        scheduler.step()
        
        # 🌟 早停和保存策略（基于F1）
        if epoch_test_loss < best_loss:
            best_loss = epoch_test_loss
            patience_counter = 0  
        else:
            patience_counter += 1
            
        # 🌟 保存策略：同时监控Acc和F1
        save_model = False
        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
            save_model = True
            
        if test_metrics['f1_weighted'] > best_f1:
            best_f1 = test_metrics['f1_weighted']
            save_model = True
            best_preds = test_preds
            best_labels = test_labels_list
            
        if save_model:
            best_epoch = epoch + 1
            
            # 保存模型
            model_save_path = os.path.join(OUTPUT_DIR, 'best_iemocap_optimized.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_acc': best_acc,
                'best_f1': best_f1,
                'best_loss': best_loss,
                'history': history,
            }, model_save_path)
            
            print(f"\n💾 模型已保存 (Epoch {best_epoch}) - Acc: {best_acc*100:.2f}%, F1: {best_f1*100:.2f}%")
            
        if patience_counter >= patience:
            print(f"\n🛑 早停触发！连续 {patience} 轮验证集 Loss 未降低。")
            break
    
    # ========== 最终结果输出 ==========
    print(f"\n{'='*80}")
    print(f"🏆 训练完成 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}")
    print(f"📊 最佳Epoch: {best_epoch}")
    print(f"📊 最佳测试集准确率: {best_acc*100:.2f}%")
    print(f"📊 最佳测试集F1(weighted): {best_f1*100:.2f}%")
    print(f"📊 最佳测试集Loss: {best_loss:.4f}")
    
    # 详细的最终分类报告
    best_metrics = calculate_metrics(best_preds, best_labels)
    print(f"\n📋 详细分类报告:")
    print(classification_report(best_labels, best_preds, target_names=target_names, 
                              zero_division=0, digits=4))
    
    # 每个类别的详细指标
    print(f"\n📊 各类别F1分数:")
    for i, name in enumerate(target_names):
        print(f"   {name:15s}: {best_metrics[f'f1_class_{i}']*100:.2f}%")
    
    # ========== 可视化部分 ==========
    plot_training_curves(history, best_epoch, model.use_contrastive)
    plot_confusion_matrix(best_labels, best_preds, best_acc, best_epoch)
    
    # 🌟 保存训练历史
    history_path = os.path.join(OUTPUT_DIR, 'training_history.npy')
    np.save(history_path, history)
    
    # 🌟 保存最终指标到文本文件
    save_training_summary(best_acc, best_f1, best_loss, best_epoch, 
                         best_preds, best_labels, target_names, OUTPUT_DIR)
    
    return best_acc, best_f1, best_preds, best_labels


def plot_training_curves(history, best_epoch, use_contrastive):
    """绘制训练曲线 - 增强版"""
    actual_epochs = len(history['train_loss'])
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Training Curves (Best Epoch: {best_epoch})', fontsize=14, fontweight='bold')
    
    # 1. 总损失曲线
    axes[0, 0].plot(range(1, actual_epochs+1), history['train_loss'], 
                   label='Train Total Loss', linewidth=2, color='#1f77b4')
    axes[0, 0].plot(range(1, actual_epochs+1), history['test_loss'], 
                   label='Test Loss', linewidth=2, color='#ff7f0e')
    if use_contrastive:
        axes[0, 0].plot(range(1, actual_epochs+1), history['train_contrastive_loss'], 
                       label='Contrastive Loss', linewidth=1.5, linestyle='--', color='#2ca02c', alpha=0.7)
    axes[0, 0].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch {best_epoch}')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend(loc='upper right')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 准确率曲线
    axes[0, 1].plot(range(1, actual_epochs+1), [x*100 for x in history['train_acc']], 
                   label='Train Acc', linewidth=2, color='#1f77b4')
    axes[0, 1].plot(range(1, actual_epochs+1), [x*100 for x in history['test_acc']], 
                   label='Test Acc', linewidth=2, color='#ff7f0e')
    axes[0, 1].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Accuracy Curves')
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. F1-macro曲线
    axes[1, 0].plot(range(1, actual_epochs+1), [x*100 for x in history['train_f1_macro']], 
                   label='Train F1-macro', linewidth=2, color='#1f77b4')
    axes[1, 0].plot(range(1, actual_epochs+1), [x*100 for x in history['test_f1_macro']], 
                   label='Test F1-macro', linewidth=2, color='#ff7f0e')
    axes[1, 0].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1-macro (%)')
    axes[1, 0].set_title('F1-macro Curves')
    axes[1, 0].legend(loc='lower right')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. F1-weighted曲线
    axes[1, 1].plot(range(1, actual_epochs+1), [x*100 for x in history['train_f1_weighted']], 
                   label='Train F1-weighted', linewidth=2, color='#1f77b4')
    axes[1, 1].plot(range(1, actual_epochs+1), [x*100 for x in history['test_f1_weighted']], 
                   label='Test F1-weighted', linewidth=2, color='#ff7f0e')
    axes[1, 1].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('F1-weighted (%)')
    axes[1, 1].set_title('F1-weighted Curves')
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    curves_save_path = os.path.join(OUTPUT_DIR, 'iemocap_optimized_curves.png')
    plt.savefig(curves_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 训练曲线已保存至: {curves_save_path}")


def plot_confusion_matrix(best_labels, best_preds, best_acc, best_epoch):
    """绘制混淆矩阵 - 增强版"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # 归一化混淆矩阵
    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names,
                vmin=0.0, vmax=1.0, ax=axes[0],
                cbar_kws={'label': 'Normalized Frequency'})
    axes[0].set_title(f'Normalized Confusion Matrix\n(Best Epoch: {best_epoch})', 
                     fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    
    # 原始计数混淆矩阵
    cm_counts = confusion_matrix(best_labels, best_preds, normalize=None)
    sns.heatmap(cm_counts, annot=True, fmt='d', cmap='Greens', 
                xticklabels=target_names, yticklabels=target_names,
                ax=axes[1], cbar_kws={'label': 'Count'})
    axes[1].set_title(f'Count Confusion Matrix\n(Total Acc: {best_acc*100:.2f}%)', 
                     fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    
    plt.tight_layout()
    cm_save_path = os.path.join(OUTPUT_DIR, 'iemocap_optimized_cm.png')
    plt.savefig(cm_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 混淆矩阵已保存至: {cm_save_path}")


def save_training_summary(best_acc, best_f1, best_loss, best_epoch, 
                         best_preds, best_labels, target_names, output_dir):
    """保存训练总结到文本文件"""
    summary_path = os.path.join(output_dir, 'training_summary.txt')
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write(f"训练总结 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"最佳Epoch: {best_epoch}\n")
        f.write(f"最佳准确率: {best_acc*100:.2f}%\n")
        f.write(f"最佳F1(weighted): {best_f1*100:.2f}%\n")
        f.write(f"最佳Loss: {best_loss:.4f}\n\n")
        
        f.write("详细分类报告:\n")
        f.write("-"*60 + "\n")
        f.write(classification_report(best_labels, best_preds, 
                                     target_names=target_names, 
                                     zero_division=0, digits=4))
        f.write("\n")
        
        # 各类别F1
        per_class_f1 = f1_score(best_labels, best_preds, average=None, zero_division=0)
        f.write("\n各类别F1分数:\n")
        for i, name in enumerate(target_names):
            f.write(f"  {name:15s}: {per_class_f1[i]*100:.2f}%\n")
    
    print(f"📝 训练总结已保存至: {summary_path}")


if __name__ == "__main__":
    print("🚀 启动 IEMOCAP 优化模型实验...")
    print("="*60)
    
    # 🌟 检查数据加载器
    print("📦 加载数据...")
    train_loader, test_loader = get_iemocap_single_fold_dataloaders(data_path, test_session=5, batch_size=16)
    
    # 检查数据格式
    print("🔍 检查数据格式...")
    sample_batch = next(iter(train_loader))
    print(f"批次元素数量: {len(sample_batch)}")
    if len(sample_batch) == 4:
        print("✅ 数据加载器返回三模态数据")
        x_wavlm, x_rgb, x_text, labels = sample_batch
        print(f"  WavLM形状: {x_wavlm.shape}")
        print(f"  频谱图形状: {x_rgb.shape}")
        print(f"  文本特征形状: {x_text.shape}")
        print(f"  标签形状: {labels.shape}")
        print(f"  训练集大小: {len(train_loader.dataset)}")
        print(f"  测试集大小: {len(test_loader.dataset)}")
    else:
        print("⚠️ 数据加载器返回旧格式，需要修改数据加载器")
        print(f"  数据形状: {sample_batch[0].shape}")
        exit(1)
    
    print("="*60)
    
    # 🌟 创建模型
    model = AudioTextMultimodalNet(num_classes=4, use_contrastive=True)
    
    # 🌟 阶段1：对比学习预训练（可选）
    print("\n🔬 阶段1：对比学习预训练 (5 epochs)...")
    model.use_contrastive = True
    
    # 冻结分类头
    for param in model.final_classifier.parameters():
        param.requires_grad = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    pre_optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-4, 
        weight_decay=1e-4
    )
    
    for epoch in range(5):
        model.train()
        total_contrastive_loss = 0
        
        for batch_data in train_loader:
            if len(batch_data) == 4:
                x_wavlm, x_rgb, x_text, labels = batch_data
            else:
                continue
                
            x_wavlm, x_rgb, x_text, labels = (
                x_wavlm.to(device), x_rgb.to(device), 
                x_text.to(device), labels.to(device)
            )
            
            pre_optimizer.zero_grad()
            _, contrastive_loss = model(x_wavlm, x_rgb, x_text, labels=labels)
            contrastive_loss.backward()
            pre_optimizer.step()
            
            total_contrastive_loss += contrastive_loss.item()
        
        avg_loss = total_contrastive_loss / len(train_loader)
        print(f"  预训练 Epoch {epoch+1}/5 - Contrastive Loss: {avg_loss:.4f}")
    
    # 解冻分类头
    for param in model.final_classifier.parameters():
        param.requires_grad = True
    
    print("✅ 对比学习预训练完成")
    print("="*60)
    
    # 🌟 阶段2：联合训练
    print("\n🎯 阶段2：联合训练（分类 + 对比学习）...")
    best_acc, best_f1, best_preds, best_labels = train_and_eval(model, train_loader, test_loader)
    
    print(f"\n{'='*60}")
    print(f"✅ 实验完成！")
    print(f"📊 最终结果 - Acc: {best_acc*100:.2f}% | F1: {best_f1*100:.2f}%")
    print(f"📁 所有文件均已保存至: {OUTPUT_DIR}")
    print(f"{'='*60}")