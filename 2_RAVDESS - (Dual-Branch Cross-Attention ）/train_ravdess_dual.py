import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# 🌟 必须使用返回纯 1D 波形的 Dataset！
from ravdess_wavlm_dataset import get_dataloaders
from model_ravdess_dual import DualBranchCrossAttnNet

# ================= 全局配置 =================
data_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\RAVDESS"

# 🌟 专属输出目录：所有产物都会保存在这里
OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\2_RAVDESS - (Dual-Branch Cross-Attention ）"
os.makedirs(OUTPUT_DIR, exist_ok=True) 

target_names = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

def train_and_eval(model, train_loader, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 🌟 RAVDESS 类别分布均匀，只需微调容易混淆的类别权重即可
    class_weights = torch.tensor([1.0, 1.0, 1.2, 1.0, 1.0, 1.2, 1.0, 1.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(weight=class_weights, gamma=2.0)

    # AdamW 配合铁血 Weight Decay (0.01)
    optimizer = optim.AdamW(model.parameters(), lr=0.0002, weight_decay=0.01)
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
        
        # 极简静默输出模式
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
        
        print(f"Epoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}] -> 训练集 Acc: {epoch_train_acc:.2f}% | 训练集 Loss: {epoch_train_loss:.4f}，测试集 Acc: {epoch_test_acc:.2f}% | 测试集 Loss: {epoch_test_loss:.4f}")
        
        scheduler.step()
        
        # Loss 控早停
        if epoch_test_loss < best_loss:
            best_loss = epoch_test_loss
            patience_counter = 0  
        else:
            patience_counter += 1
            
        # Acc 控保存
        if epoch_test_acc > best_acc:
            best_acc = epoch_test_acc 
            best_preds = current_preds    
            best_labels = current_labels
            
            # 🌟 定向保存：最优权重
            model_save_path = os.path.join(OUTPUT_DIR, 'best_ravdess_dual_crossattn.pth')
            torch.save(model.state_dict(), model_save_path)
            
        if patience_counter >= patience:
            print(f"\n🛑 早停触发！连续 {patience} 轮验证集 Loss 未降低。")
            break
            
    print(f"\n🏆 训练完成！全局最高测试集准确率: {best_acc:.2f}%")
    print(classification_report(best_labels, best_preds, target_names=target_names, zero_division=0))
    
    # 🌟 定向保存：双曲线图
    actual_epochs = len(history['train_loss']) 
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, actual_epochs+1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, actual_epochs+1), history['test_loss'], label='Test Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(range(1, actual_epochs+1), history['train_acc'], label='Train Acc')
    plt.plot(range(1, actual_epochs+1), history['test_acc'], label='Test Acc')
    plt.title('Accuracy Curve')
    plt.legend()
    plt.grid(True)
    
    curves_save_path = os.path.join(OUTPUT_DIR, 'ravdess_dual_curves.png')
    plt.savefig(curves_save_path, dpi=300)
    plt.close()

    # 🌟 定向保存：归一化混淆矩阵
    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Oranges', 
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'Normalized CM (Acc: {best_acc:.2f}%)')
    
    cm_save_path = os.path.join(OUTPUT_DIR, 'ravdess_dual_cm.png')
    plt.savefig(cm_save_path, dpi=300)
    plt.close()

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    train_loader, test_loader = get_dataloaders(data_path, batch_size=16)
    model = DualBranchCrossAttnNet(num_classes=8) 
    train_and_eval(model, train_loader, test_loader)
    print(f"\n✅ 所有文件均已成功保存至: {OUTPUT_DIR}")