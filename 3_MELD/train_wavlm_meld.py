import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# 导入 MELD 专属数据加载器
from meld_dataset import get_meld_dataloaders
from model_wavlm_proj_MELD import MultiModalFusionNet

# ================= 全局配置 =================
meld_root_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\MELD"

# 🌟 专属输出目录
OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\3_MELD"
os.makedirs(OUTPUT_DIR, exist_ok=True)  

# MELD 7 分类
target_names = ['Neutral', 'Joy', 'Sadness', 'Anger', 'Surprise', 'Disgust', 'Fear']

# 🌟 接收三个 DataLoader
def train_and_eval(model, train_loader, val_loader, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # ==========================================
    # 🌟 核心升级 1：温和权重 + 标签平滑 (彻底替代极端的 FocalLoss)
    # [Neutral, Joy, Sadness, Anger, Surprise, Disgust, Fear]
    # ==========================================
    meld_weights = torch.tensor([1.0, 1.2, 2.0, 1.5, 1.5, 2.5, 2.5], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=meld_weights, label_smoothing=0.1)
    
    # ==========================================
    # 🌟 核心升级 2：L2正则强化 (抗过拟合)
    # weight_decay 提升到 1e-2
    # ==========================================
    optimizer = optim.AdamW(model.parameters(), lr=0.00005, weight_decay=5e-2)
    epochs = 100
    warmup_epochs = 10
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    
    best_acc = 0.0
    best_test_acc = 0.0
    best_loss = float('inf') 
    best_preds, best_labels = [], []
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    patience = 40
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        total_loss, correct_train, total_train = 0.0, 0, 0
        current_lr = optimizer.param_groups[0]['lr']
        
        # ---------------- 训练阶段 ----------------
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # features 就是波形，网络内部会自动分流给 WavLM 和 Log-Mel 提取器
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
            
        model.eval()
        
        # ---------------- 验证阶段 (Val) ----------------
        val_loss, correct_val, total_val = 0.0, 0, 0
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100 * correct_val / total_val
        
        # ---------------- 测试阶段 (Test) ----------------
        test_loss, correct_test, total_test = 0.0, 0, 0
        current_preds, current_labels = [], []
        with torch.no_grad():
            for features, labels in test_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                test_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()
                current_preds.extend(predicted.cpu().numpy())
                current_labels.extend(labels.cpu().numpy())
                
        epoch_test_loss = test_loss / len(test_loader)
        epoch_test_acc = 100 * correct_test / total_test
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        
        # 🌟 极其清爽的无进度条单行输出
        print(f"Epoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}] -> 训练集 Acc: {epoch_train_acc:.2f}% | 训练集 Loss: {epoch_train_loss:.4f} ，测试集 Acc: {epoch_test_acc:.2f}% | 测试集 Loss: {epoch_test_loss:.4f}，验证集 Acc: {epoch_val_acc:.2f}% | 验证集 Loss: {epoch_val_loss:.4f}")
        
        scheduler.step()
        
        # 🌟 严谨逻辑：用验证集 (Val) 控早停和保存，确保测试集 (Test) 不发生数据泄露
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            patience_counter = 0  
        else:
            patience_counter += 1
            
        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc # 记录 Val 最好成绩
            best_test_acc = epoch_test_acc # 顺便记下此时真实的 Test 成绩
            best_preds = current_preds    
            best_labels = current_labels
            
            # 定向保存
            model_save_path = os.path.join(OUTPUT_DIR, f'best_meld_mobilevit_Val{best_acc:.2f}_Test{best_test_acc:.2f}.pth')
            torch.save(model.state_dict(), model_save_path)
            
        if patience_counter >= patience:
            print(f"\n🛑 早停触发！连续 {patience} 轮验证集 Loss 未降低。")
            break
            
    print(f"\n🏆 MELD 训练完成！此模型最高验证集准确率: {best_acc:.2f}% (对应测试集: {best_test_acc:.2f}%)")
    print(classification_report(best_labels, best_preds, target_names=target_names, zero_division=0))
    
    # ================= 🌟 定向保存：训练曲线图 =================
    actual_epochs = len(history['train_loss']) 
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, actual_epochs+1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, actual_epochs+1), history['test_loss'], label='Test Loss')
    plt.title('MELD Loss Curve')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, actual_epochs+1), history['train_acc'], label='Train Acc')
    plt.plot(range(1, actual_epochs+1), history['test_acc'], label='Test Acc')
    plt.title('MELD Accuracy Curve')
    plt.legend()
    plt.grid(True)
    
    curves_save_path = os.path.join(OUTPUT_DIR, f'meld_training_curves_Test{best_test_acc:.2f}.png')
    plt.savefig(curves_save_path, dpi=300)
    plt.close()

    # ================= 🌟 定向保存：归一化混淆矩阵 =================
    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'MELD Normalized CM (Test Acc: {best_test_acc:.2f}%)')
    
    cm_save_path = os.path.join(OUTPUT_DIR, f'meld_confusion_matrix_Test{best_test_acc:.2f}.png')
    plt.savefig(cm_save_path, dpi=300)
    plt.close('all')

    return best_test_acc

if __name__ == "__main__":    
    # 🌟 加载三个数据集
    # ⚠️ 确保 ext 后缀与你文件夹里实际音频的后缀一致！
    train_loader, val_loader, test_loader = get_meld_dataloaders(meld_root_path, batch_size=16, ext='.wav')
    
    # 7 分类模型
    model = MultiModalFusionNet(num_classes=7)
    
    acc = train_and_eval(model, train_loader, val_loader, test_loader)

    print("\n" + "📊" * 15)
    print(f"✅ 结果已全部归档至: {OUTPUT_DIR}")
    print(f"✅ 最终测试集成绩: {acc:.2f}%")