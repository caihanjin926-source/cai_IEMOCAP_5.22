import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import torch.nn.functional as F
from ravdess_wavlm_dataset import get_dataloaders
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

# 换成你解压 Audio_Speech_Actors_01-24.zip 的根目录
data_path = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\RAVDESS"
train_loader, test_loader = get_dataloaders(data_path, batch_size=16)

# 换成 RAVDESS 的 8 种情绪
target_names = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, reduction='mean'):
        """
        多分类 Focal Loss
        :param weight: 各类别的权重张量 (应对数量不平衡)
        :param gamma: 难易样本调节参数 (通常设为 2.0)
        """
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # 1. 计算标准的交叉熵 Loss (自带 LogSoftmax，极其稳定)
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        # 2. 逆推计算预测正确的概率 Pt
        # 因为 ce_loss = -log(Pt)，所以 exp(-ce_loss) 就是 Pt
        pt = torch.exp(-ce_loss)
        
        # 3. 套用 Focal Loss 核心公式: (1 - Pt)^gamma * CE_Loss
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def train_and_eval(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 终极训练启动！计算设备: {device}")
    
    model.to(device)
    # class_weights = torch.tensor([1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32).to(device)
# 将第 3 个位置 (Sad) 的权重从 1.0 提升到 1.5 甚至 2.0
    class_weights = torch.tensor([1.2, 1.0, 1.0, 1.8, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32).to(device)    
    # 2. 引入权重，并加入 0.1 的标签平滑 (Label Smoothing)
    # criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    criterion = FocalLoss(weight=class_weights, gamma=2.0)
   

    # 🗡️ 减负 1: 将 weight_decay 从 0.05 下调到 0.01，解开模型的束缚
   # 基础学习率 1e-4，weight_decay 降低到 1e-4 (大模型特征已经够强了，不用狠狠压制)
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    epochs = 200
    warmup_epochs = 10  # 拿出前 10 个 Epoch 做预热
    
    # 🌟 改进 1: 预热阶段 (LinearLR)
    # 让学习率从极小值 (0.0003 * 0.01 = 3e-6) 慢慢爬坡到 0.0003，防止初始权重被破坏
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    
    # 🌟 改进 2: 余弦退火阶段 (CosineAnnealingLR)
    # 预热结束后，开始平滑下降，彻底消除后期的剧烈震荡
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    
    # 🌟 改进 3: 将两个调度器按顺序无缝拼接
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    
    best_acc = 0.0
    best_loss = float('inf') # 🌟 新增：记录最低的 Loss，初始值设为无穷大
    best_preds, best_labels = [], []
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    # 早停机制变量
    patience = 50
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        total_loss, correct_train, total_train = 0.0, 0, 0
        
        # 获取当前学习率用于显示
        current_lr = optimizer.param_groups[0]['lr']
        
        for features, labels in train_loader:
            # 【重要】去掉了 repeat 代码！现在吃的是原生的 梅尔+差分 三通道特征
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
            
        # 结算当前 Epoch 的训练指标
        epoch_train_loss = total_loss / len(train_loader)
        epoch_train_acc = 100 * correct_train / total_train
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
            
        # ---------------- 测试阶段 ----------------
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
                
       # 结算当前 Epoch 的测试指标
        epoch_test_loss = total_test_loss / len(test_loader) 
        epoch_test_acc = 100 * correct_test / total_test
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        
        # 🌟 修改 2：极其干净且对齐的一行控制台输出
        print(f"Epoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}] -> 训练集 Acc: {epoch_train_acc:.2f}% | 训练集 Loss: {epoch_train_loss:.4f}，测试集 Acc: {epoch_test_acc:.2f}% | 测试集 Loss: {epoch_test_loss:.4f}")
        
        # 步进学习率调度器
        scheduler.step()
        
#  # ---------------- 保存与早停逻辑 (基于 Loss 优化) ----------------
#         epoch_test_loss = total_test_loss / len(test_loader) # 当前轮的 Test Loss
        
#         if epoch_test_loss < best_loss:
#             print(f"🌟 验证集 Loss 创下新低: {epoch_test_loss:.4f} (之前是 {best_loss:.4f})，保存权重！")
#             best_loss = epoch_test_loss
#             best_acc = epoch_test_acc # 顺便记录下 Loss 最低时的准确率
#             best_preds = current_preds
#             best_labels = current_labels
#             torch.save(model.state_dict(), 'best_ravdess_mobilevit.pth')
#             patience_counter = 0  # Loss 降低了，重置早停计数器
#         else:
#             patience_counter += 1
#             print(f"⚠️ 验证集 Loss 未降低，早停倒计时: {patience_counter}/{patience}")
            
#         if patience_counter >= patience:
#             print(f"\n🛑 连续 {patience} 个 Epoch 验证集 Loss 没有持续降低，触发早停，提前结束！")
#             break
# ---------------- 保存与早停逻辑 (解耦：Loss控早停，Acc控保存) ----------------
        epoch_test_loss = total_test_loss / len(test_loader) # 当前轮的 Test Loss
        
        # 1. 早停机制 (完全基于 Loss)
        if epoch_test_loss < best_loss:
            best_loss = epoch_test_loss
            patience_counter = 0  # Loss 降低了，重置早停计数器
            print(f"📉 验证集 Loss 降至 {epoch_test_loss:.4f}，早停计数器重置。")
        else:
            patience_counter += 1
            print(f"⚠️ 验证集 Loss 未降低，早停倒计时: {patience_counter}/{patience}")
            
        # 2. 权重保存机制 (完全基于 Acc)
        if epoch_test_acc > best_acc:
            print(f"🌟 验证集 Acc 创下新高: {epoch_test_acc:.2f}% (之前是 {best_acc:.2f}%)，保存最优权重！")
            best_acc = epoch_test_acc 
            best_preds = current_preds    # 确保最后画混淆矩阵用的是最高 Acc 时的预测结果
            best_labels = current_labels
            torch.save(model.state_dict(), 'best_ravdess_mobilevit.pth')
            
        # 3. 触发早停判定
        if patience_counter >= patience:
            print(f"\n🛑 连续 {patience} 个 Epoch 验证集 Loss 没有持续降低，触发早停，提前结束！")
            break
            
    # ================= 画图与评估 (保持不变) =================
    print(f"\n🏆 训练完成！全局最高测试集准确率: {best_acc:.2f}%")
    print(classification_report(best_labels, best_preds, target_names=target_names, zero_division=0))
    
    # 绘制双曲线图
    plt.figure(figsize=(14, 6))
    actual_epochs = len(history['train_loss']) # 适配早停后的真实周期数
    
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
    
    plt.savefig('ravdess_training_curves.png', dpi=300)
    plt.show()

    # 绘制橘色归一化混淆矩阵
    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Oranges', 
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'Normalized Confusion Matrix (Acc: {best_acc:.2f}%)')
    plt.savefig('ravdess_confusion_matrix_normalized.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    from model_wavlm_proj import WavLM_MobileViT # 确保与你实际代码一致
    model = WavLM_MobileViT(num_classes=8) 
    train_and_eval(model)