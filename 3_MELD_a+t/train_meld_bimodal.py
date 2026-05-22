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
from sklearn.metrics import confusion_matrix, classification_report
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import WeightedRandomSampler, DataLoader
import numpy as np

from meld_trimodal_dataset import MELDTrimodalDataset
from model_meld_trimodal import MELDBimodalNet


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


MELD_ROOT = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\MELD"
train_csv = os.path.join(MELD_ROOT, "train_sent_emo.csv")
train_audio_dir = os.path.join(MELD_ROOT, "Atrain")
dev_csv = os.path.join(MELD_ROOT, "dev_sent_emo.csv")
dev_audio_dir = os.path.join(MELD_ROOT, "Cval")
OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\3_MELD_a+t"
os.makedirs(OUTPUT_DIR, exist_ok=True)
target_names = ['Neutral', 'Joy', 'Sadness', 'Anger', 'Surprise', 'Fear', 'Disgust']


def train_and_eval():
    print("\n" + "="*50)
    print("🔥 MELD 双模态 (BERT + WavLM) 精简网络 🔥")
    print("="*50)

    train_dataset = MELDTrimodalDataset(train_csv, train_audio_dir)
    test_dataset = MELDTrimodalDataset(dev_csv, dev_audio_dir)

    train_labels = [s['label'] for s in train_dataset.samples]
    class_counts = np.bincount(train_labels, minlength=7)
    print(f"训练集类别分布: {dict(zip(target_names, class_counts.tolist()))}")

    # WeightedRandomSampler: Fear(5) 和 Disgust(6) 拉满采样
    class_weights_sampler = [1.0, 1.5, 2.0, 1.5, 2.0, 8.0, 12.0]
    sample_weights = [class_weights_sampler[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler, num_workers=2, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MELDBimodalNet(num_classes=7).to(device)

    alpha = torch.tensor([0.5, 1.0, 1.5, 1.0, 1.2, 3.0, 4.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0, reduction='mean')

    bert_params = list(model.text_encoder.parameters())
    wavlm_params = list(model.wavlm.parameters())
    bert_wavlm_ids = set(map(id, bert_params + wavlm_params))
    head_params = [p for p in model.parameters() if id(p) not in bert_wavlm_ids]

    optimizer = optim.AdamW(
        [
            {"params": bert_params, "lr": 1e-5},
            {"params": wavlm_params, "lr": 3e-5},
            {"params": head_params, "lr": 1e-4},
        ],
        weight_decay=0.02,
    )

    epochs = 80
    warmup_epochs = 5
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])

    best_acc = 0.0
    best_loss = float('inf')
    best_preds, best_labels = [], []
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    patience = 25
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss, correct_train, total_train = 0.0, 0, 0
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
            for batch in test_loader:
                waveform = batch['waveform'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)

                outputs = model(waveform, input_ids, attention_mask)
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

        print(f"Epoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}] -> "
              f"Train Acc: {epoch_train_acc:.2f}% | Train Loss: {epoch_train_loss:.4f}，"
              f"Test Acc: {epoch_test_acc:.2f}% | Test Loss: {epoch_test_loss:.4f}")

        scheduler.step()

        if epoch_test_loss < best_loss:
            best_loss = epoch_test_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch_test_acc > best_acc:
            best_acc = epoch_test_acc
            best_preds = current_preds
            best_labels = current_labels
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_meld_bimodal.pth'))

        if patience_counter >= patience:
            print(f"\n🛑 触发早停。连续 {patience} 轮测试 Loss 未见改善。")
            break

    print(f"\n🏆 MELD 双模态训练结束！全局最高测试集准确率: {best_acc:.2f}%")
    print(classification_report(best_labels, best_preds, target_names=target_names, zero_division=0))

    actual_epochs = len(history['train_loss'])
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, actual_epochs+1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, actual_epochs+1), history['test_loss'], label='Test Loss')
    plt.title('MELD Bimodal Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(range(1, actual_epochs+1), history['train_acc'], label='Train Acc')
    plt.plot(range(1, actual_epochs+1), history['test_acc'], label='Test Acc')
    plt.title('MELD Bimodal Accuracy Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_bimodal_curves.png'), dpi=300)
    plt.close()

    cm_normalized = confusion_matrix(best_labels, best_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Purples',
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'MELD Bimodal Normalized CM (Acc: {best_acc:.2f}%)')
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_bimodal_cm.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    train_and_eval()
