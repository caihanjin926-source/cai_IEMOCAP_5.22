import os
import warnings
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import WeightedRandomSampler, DataLoader

# 导入用户自定义的数据集和模型模块
from meld_trimodal_dataset import MELDTrimodalDataset
from model_meld_trimodal import MELDTrimodalNet


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_weight = (1 - p_t) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_weight = alpha_t * focal_weight
        loss = focal_weight * ce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


# ================= 数据集物理路径配置 =================
MELD_ROOT = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\MELD"

# 训练集 (Train)
train_csv = os.path.join(MELD_ROOT, "train_sent_emo.csv")
train_audio_dir = os.path.join(MELD_ROOT, "Atrain")

# 验证集 (Dev / Validation)
dev_csv = os.path.join(MELD_ROOT, "dev_sent_emo.csv")
dev_audio_dir = os.path.join(MELD_ROOT, "Cval")  # 依据您原代码保留的目录映射

# 测试集 (Test) - 新增引入官方独立的测试集
test_csv = os.path.join(MELD_ROOT, "test_sent_emo.csv")
test_audio_dir = os.path.join(MELD_ROOT, "Btest")  # 假设测试集解压后对应文件夹为 Btest

OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\3_MELD_a+t"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 4 分类目标映射
target_names = ['Neutral', 'Positive', 'Neg-Low', 'Neg-High']
NUM_CLASSES = 4


def evaluate_epoch(model, dataloader, criterion, device):
    """
    通用的评估函数，计算指定 DataLoader 的平均损失、Acc 和加权 F1 值
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            waveform = batch['waveform'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            outputs = model(waveform, input_ids, attention_mask)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = total_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    # 采用 weighted 平均计算多分类的综合 F1 指标
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels


def train_and_eval():
    print("\n" + "="*60)
    print("🔥 MELD 三分集 (Train/Dev/Test) 综合评估实验 🔥")
    print("="*60)

    # 1. 实例化三大独立分集
    train_dataset = MELDTrimodalDataset(train_csv, train_audio_dir, num_classes=NUM_CLASSES)
    dev_dataset = MELDTrimodalDataset(dev_csv, dev_audio_dir, num_classes=NUM_CLASSES)
    test_dataset = MELDTrimodalDataset(test_csv, test_audio_dir, num_classes=NUM_CLASSES)

    # 打印各大集合的数据规模
    print(f"数据加载完毕 -> 训练集: {len(train_dataset)} | 验证集: {len(dev_dataset)} | 测试集: {len(test_dataset)}")

    # 提取标签用于分布统计与计算采样权重
    train_labels = [s['label'] for s in train_dataset.samples]
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    print(f"训练集类别分布: {dict(zip(target_names, class_counts.tolist()))}")

    # 设定平滑的样本权重以缓解类别倾斜
    class_weights_sampler = [1.0, 1.0, 1.5, 1.2]
    sample_weights = [class_weights_sampler[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)

    # 2. 构建数据加载流
    train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler, num_workers=2, drop_last=True)
    dev_loader = DataLoader(dev_dataset, batch_size=8, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MELDTrimodalNet(num_classes=NUM_CLASSES).to(device)

    # 损失函数配置
    alpha = torch.tensor([0.8, 1.0, 1.2, 1.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=1.0, reduction='mean')

    # 异步参数提取与优化器构建
    bert_params = [p for p in model.text_encoder.parameters() if p.requires_grad]
    wavlm_params = [p for p in model.wavlm.parameters() if p.requires_grad]
    bert_wavlm_ids = set(map(id, bert_params + wavlm_params))
    head_params = [p for p in model.parameters() if id(p) not in bert_wavlm_ids and p.requires_grad]

    optimizer = optim.AdamW(
        [
            {"params": bert_params, "lr": 1e-5},
            {"params": head_params, "lr": 8e-5},
        ],
        weight_decay=0.05,
    )

    epochs = 80
    warmup_epochs = 5
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])

    # 历史记录缓存
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'dev_loss': [], 'dev_acc': [], 'dev_f1': [],
        'test_loss': [], 'test_acc': [], 'test_f1': []
    }

    # 实验标准: 基于【验证集 (Dev) 的 F1 值】驱动权重保留与早停判断
    best_dev_f1 = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, 'best_meld_4class.pth')
    
    patience = 25
    patience_counter = 0

    for epoch in range(epochs):
        # ================= 训练阶段 =================
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        train_preds, train_labels_list = [], []
        current_lr = optimizer.param_groups[0]['lr']

        for batch in train_loader:
            waveform = batch['waveform'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(waveform, input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            train_preds.extend(predicted.cpu().numpy())
            train_labels_list.extend(labels.cpu().numpy())

        # 计算训练集指标
        epoch_train_loss = total_loss / len(train_loader)
        epoch_train_acc = 100 * correct / total
        epoch_train_f1 = f1_score(train_labels_list, train_preds, average='weighted')

        # ================= 验证与测试阶段 =================
        # 同步获取验证集与测试集的状态
        epoch_dev_loss, epoch_dev_acc, epoch_dev_f1, _, _ = evaluate_epoch(model, dev_loader, criterion, device)
        epoch_test_loss, epoch_test_acc, epoch_test_f1, _, _ = evaluate_epoch(model, test_loader, criterion, device)

        # 写入历史轨迹
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['train_f1'].append(epoch_train_f1)
        
        history['dev_loss'].append(epoch_dev_loss)
        history['dev_acc'].append(epoch_dev_acc)
        history['dev_f1'].append(epoch_dev_f1)
        
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        history['test_f1'].append(epoch_test_f1)

        # 控制台终端全景输出
        print(f"\nEpoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}]")
        print(f"  ├─ Train -> Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2f}% | F1: {epoch_train_f1:.4f}")
        print(f"  ├─ Dev   -> Loss: {epoch_dev_loss:.4f} | Acc: {epoch_dev_acc:.2f}% | F1: {epoch_dev_f1:.4f}")
        print(f"  └─ Test  -> Loss: {epoch_test_loss:.4f} | Acc: {epoch_test_acc:.2f}% | F1: {epoch_test_f1:.4f}")

        scheduler.step()

        # ================= 模型持久化与早停监控 =================
        # 严谨准则：仅当验证集 F1 创新高时，刷新最佳记录，并重置早停计数器
        if epoch_dev_f1 > best_dev_f1:
            best_dev_f1 = epoch_dev_f1
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  🌟 验证集 F1 创新高 ({best_dev_f1:.4f})，已实时保存全局最佳模型权重。")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\n🛑 触发早停策略。连续 {patience} 轮 Epoch 验证集 F1 未见超越。")
            break

    # ================= 终局测试评估与制图 =================
    print("\n" + "="*60)
    print("🏆 训练实验完美收官，正加载最佳检查点执行最终测试集推断...")
    
    # 重新加载最高点参数进行完全干净独立的测试评估
    best_model = MELDTrimodalNet(num_classes=NUM_CLASSES).to(device)
    best_model.load_state_dict(torch.load(best_model_path))
    
    _, final_test_acc, final_test_f1, test_preds, test_targets = evaluate_epoch(best_model, test_loader, criterion, device)
    
    print(f"🎯 最终全局独立测试集推断结果 -> Accuracy: {final_test_acc:.2f}% | Weighted F1: {final_test_f1:.4f}")
    print("\n详细多类指标评估矩阵:")
    print(classification_report(test_targets, test_preds, target_names=target_names, zero_division=0))

    # 1. 绘制综合性能曲线图 (Loss / Accuracy / F1)
    actual_epochs = len(history['train_loss'])
    x_axis = range(1, actual_epochs + 1)
    
    plt.figure(figsize=(18, 5))
    
    # Loss 趋势
    plt.subplot(1, 3, 1)
    plt.plot(x_axis, history['train_loss'], label='Train')
    plt.plot(x_axis, history['dev_loss'], label='Dev')
    plt.plot(x_axis, history['test_loss'], label='Test')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    # Accuracy 趋势
    plt.subplot(1, 3, 2)
    plt.plot(x_axis, history['train_acc'], label='Train')
    plt.plot(x_axis, history['dev_acc'], label='Dev')
    plt.plot(x_axis, history['test_acc'], label='Test')
    plt.title('Accuracy Curve (%)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    # F1-Score 趋势
    plt.subplot(1, 3, 3)
    plt.plot(x_axis, history['train_f1'], label='Train')
    plt.plot(x_axis, history['dev_f1'], label='Dev')
    plt.plot(x_axis, history['test_f1'], label='Test')
    plt.title('Weighted F1-Score Curve')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_4class_comprehensive_curves.png'), dpi=300)
    plt.close()

    # 2. 绘制最终测试集混淆矩阵
    cm_normalized = confusion_matrix(test_targets, test_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Purples',
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'MELD Final Test CM (Acc: {final_test_acc:.2f}% | F1: {final_test_f1:.4f})')
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_4class_final_test_cm.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    train_and_eval()