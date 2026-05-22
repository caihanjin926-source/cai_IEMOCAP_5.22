import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# 导入你自己的模块
from ravdess_wavlm_dataset import get_dataloaders
from model_wavlm_proj import WavLM_MobileViT

# ================= 全局配置 =================
data_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\RAVDESS"
target_names = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

def set_seed(seed):
    """一键固定随机种子，确保每次实验的可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"\n✅ 随机种子已固定为: {seed}")

# ================= 损失函数 =================
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean() if self.reduction == 'mean' else focal_loss.sum()

# ================= 核心训练评估逻辑 =================
def train_and_eval(model, seed, train_loader, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 类别权重：强行让模型关注容易被误判的类别 (比如 Sad 是第 3 个)
    class_weights = torch.tensor([1.2, 1.0, 1.0, 1.8, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32).to(device)    
    criterion = FocalLoss(weight=class_weights, gamma=2.0)
    
    # 极低权重衰减，解放 WavLM 特征
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    epochs = 200
    warmup_epochs = 10
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    
    best_acc = 0.0
    best_loss = float('inf') 
    best_preds, best_labels = [], []
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    patience = 50
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        total_loss, correct_train, total_train = 0.0, 0, 0
        current_lr = optimizer.param_groups[0]['lr']
        
        # --- 极其安静的训练流 (无 tqdm) ---
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_train_loss = total_loss / len(train_loader)
        epoch_train_acc = 100 * correct_train / total_train
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
            
        # --- 极其安静的测试流 (无 tqdm) ---
        model.eval()
        total_test_loss, correct_test, total_test = 0.0, 0, 0
        current_preds, current_labels = [], []
        
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(device), labels.to(device)
                
                outputs = model(features)
                loss = criterion(outputs, labels)
                total_test_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                
                current_preds.extend(predicted.cpu().numpy())
                current_labels.extend(labels.cpu().numpy())
                
        epoch_test_loss = total_test_loss / len(test_loader)
        epoch_test_acc = 100 * correct_test / total_test
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        
        # 🌟 极其干净且对齐的一行控制台输出
        print(f"Epoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}] -> 训练集 Acc: {epoch_train_acc:.2f}% | 训练集 Loss: {epoch_train_loss:.4f}，测试集 Acc: {epoch_test_acc:.2f}% | 测试集 Loss: {epoch_test_loss:.4f}")
        
        scheduler.step()
        
        # ---------------- 保存与早停逻辑 (解耦：Loss控早停，Acc控保存) ----------------
        
        # 1. 早停机制 (完全基于 Loss)
        if epoch_test_loss < best_loss:
            best_loss = epoch_test_loss
            patience_counter = 0  
            print(f"   📉 验证集 Loss 降至 {epoch_test_loss:.4f}，早停计数器重置。")
        else:
            patience_counter += 1
            print(f"   ⚠️ 验证集 Loss 未降低，早停倒计时: {patience_counter}/{patience}")
            
        # 2. 权重保存机制 (完全基于 Acc)
        if epoch_test_acc > best_acc:
            print(f"   🌟 验证集 Acc 创下新高: {epoch_test_acc:.2f}% (之前是 {best_acc:.2f}%)，保存最优权重！")
            best_acc = epoch_test_acc 
            best_preds = current_preds    
            best_labels = current_labels
            torch.save(model.state_dict(), f'best_ravdess_mobilevit_seed{seed}_{best_acc:.2f}.pth')
            
        # 3. 触发早停判定
        if patience_counter >= patience:
            print(f"\n🛑 连续 {patience} 个 Epoch 验证集 Loss 没有持续降低，触发早停，提前结束！")
            break
            
    # ================= 绘图与结算 =================
    print(f"\n🏆 种子 {seed} 训练完成！最高测试集准确率: {best_acc:.2f}%")
    print(classification_report(best_labels, best_preds, target_names=target_names, zero_division=0))
    
    actual_epochs = len(history['train_loss']) 
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, actual_epochs+1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, actual_epochs+1), history['test_loss'], label='Test Loss')
    plt.title(f'Loss Curve (Seed {seed})')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, actual_epochs+1), history['train_acc'], label='Train Acc')
    plt.plot(range(1, actual_epochs+1), history['test_acc'], label='Test Acc')
    plt.title(f'Accuracy Curve (Seed {seed})')
    plt.legend()
    plt.grid(True)
    
    # 动态命名，防止不同种子互相覆盖
    plt.savefig(f'ravdess_training_curves_seed{seed}_{best_acc:.2f}.png', dpi=300)
    plt.close()

    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Oranges', 
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'Normalized Confusion Matrix (Seed: {seed} | Acc: {best_acc:.2f}%)')
    plt.savefig(f'ravdess_confusion_matrix_seed{seed}_{best_acc:.2f}.png', dpi=300)
    plt.close('all')

    return best_acc

# ================= 程序入口：五种子的自动巡航 =================
if __name__ == "__main__":
    seeds = [42, 3407, 1024, 2026, 31415]
    all_accuracies = []

    print("🚀 极简流水线启动！正在测试 5 组随机种子...")

    for idx, s in enumerate(seeds):
        print("\n" + "="*50)
        print(f"🔥 正在运行第 {idx+1}/5 组实验 (当前种子: {s})")
        print("="*50)
        
        # 1. 设置当前的全局随机种子
        set_seed(s)
        
        # 2. 重新加载数据 (极度重要：因为种子变了，Dataset 的打乱顺序必须随之改变)
        train_loader, test_loader = get_dataloaders(data_path, batch_size=16)
        
        # 3. 实例化全新的网络模型 (初始权重由当前种子控制)
        model = WavLM_MobileViT(num_classes=8) 
        
        # 4. 传入 seed 执行训练
        acc = train_and_eval(model, s, train_loader, test_loader)
        all_accuracies.append(acc)
        
        # 5. 暴力释放显存，防止在跑第二个种子时 GTX 5060 OOM
        del model
        torch.cuda.empty_cache()

    # ================= 最终统计 =================
    print("\n" + "📊" * 15)
    print(f"✅ 所有实验运行完毕！")
    print(f"各个种子的成绩: {all_accuracies}")
    print(f"最终平均准确率 (Mean): {np.mean(all_accuracies):.2f}%")
    print(f"标准差 (STD): {np.std(all_accuracies):.4f}")
    print("📊" * 15)