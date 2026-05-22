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
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import WeightedRandomSampler, DataLoader
import numpy as np

from meld_trimodal_dataset import MELDTrimodalDataset
from model_meld_trimodal import MELDTrimodalNet


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        if self.label_smoothing > 0:
            smooth_targets = torch.full_like(inputs, self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            log_probs = torch.log_softmax(inputs, dim=-1)
            ce_loss = -(smooth_targets * log_probs).sum(dim=-1)
        else:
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


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])


# ==================== 路径配置 ====================
MELD_ROOT = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\MELD"

train_csv = os.path.join(MELD_ROOT, "train_sent_emo.csv")
train_audio_dir = os.path.join(MELD_ROOT, "Atrain")

dev_csv = os.path.join(MELD_ROOT, "dev_sent_emo.csv")
dev_audio_dir = os.path.join(MELD_ROOT, "Cval")

test_csv = os.path.join(MELD_ROOT, "test_sent_emo.csv")
test_audio_dir = os.path.join(MELD_ROOT, "Btest")

OUTPUT_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\3_MELD_a+t"
os.makedirs(OUTPUT_DIR, exist_ok=True)

target_names = ['Neutral', 'Joy', 'Sadness', 'Anger', 'Surprise', 'Fear', 'Disgust']
NUM_CLASSES = 7


def evaluate_epoch(model, dataloader, criterion, device):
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
    epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

    return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels


def train_and_eval():
    print("\n" + "=" * 60)
    print("MELD Trimodal 7-Class  —  RoBERTa + WavLM + MobileViT")
    print("=" * 60)

    # 1. 数据集 (默认 RoBERTa tokenizer)
    train_dataset = MELDTrimodalDataset(train_csv, train_audio_dir, num_classes=NUM_CLASSES)
    dev_dataset = MELDTrimodalDataset(dev_csv, dev_audio_dir, num_classes=NUM_CLASSES)
    test_dataset = MELDTrimodalDataset(test_csv, test_audio_dir, num_classes=NUM_CLASSES)

    print(f"Data loaded -> Train: {len(train_dataset)} | Dev: {len(dev_dataset)} | Test: {len(test_dataset)}")

    train_labels = [s['label'] for s in train_dataset.samples]
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    print(f"Train class distribution: {dict(zip(target_names, class_counts.tolist()))}")

    class_weights_sampler = [1.0, 1.5, 2.0, 1.5, 2.0, 8.0, 12.0]
    sample_weights = [class_weights_sampler[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler, num_workers=2, drop_last=True)
    dev_loader = DataLoader(dev_dataset, batch_size=8, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MELDTrimodalNet(num_classes=NUM_CLASSES).to(device)

    # 2. 损失函数
    alpha = torch.tensor([0.5, 1.0, 1.5, 1.0, 1.2, 3.0, 4.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0, label_smoothing=0.05, reduction='mean')

    # 3. 异步学习率
    bert_params = [p for p in model.text_encoder.parameters() if p.requires_grad]
    wavlm_params = [p for p in model.wavlm.parameters() if p.requires_grad]
    bert_wavlm_ids = set(map(id, bert_params + wavlm_params))
    acoustic_and_head_params = [
        p for p in model.parameters() if id(p) not in bert_wavlm_ids and p.requires_grad
    ]

    optimizer = optim.AdamW(
        [
            {"params": bert_params, "lr": 1e-5},
            {"params": wavlm_params, "lr": 3e-6},
            {"params": acoustic_and_head_params, "lr": 8e-5},
        ],
        weight_decay=0.05,
    )

    epochs = 100
    warmup_epochs = 8

    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])

    # 4. EMA
    ema = EMA(model, decay=0.999)

    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'dev_loss': [], 'dev_acc': [], 'dev_f1': [],
        'test_loss': [], 'test_acc': [], 'test_f1': [],
    }

    best_dev_f1 = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, 'best_meld_trimodal.pth')
    patience = 30
    patience_counter = 0

    for epoch in range(epochs):
        # ---- Train ----
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        train_preds, train_labels_epoch = [], []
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
            ema.update()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            train_preds.extend(predicted.cpu().numpy())
            train_labels_epoch.extend(labels.cpu().numpy())

        epoch_train_loss = total_loss / len(train_loader)
        epoch_train_acc = 100 * correct / total
        epoch_train_f1 = f1_score(train_labels_epoch, train_preds, average='weighted')

        # ---- Evaluate with EMA shadow ----
        ema.apply_shadow()
        epoch_dev_loss, epoch_dev_acc, epoch_dev_f1, _, _ = evaluate_epoch(model, dev_loader, criterion, device)
        epoch_test_loss, epoch_test_acc, epoch_test_f1, _, _ = evaluate_epoch(model, test_loader, criterion, device)
        ema.restore()

        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['train_f1'].append(epoch_train_f1)
        history['dev_loss'].append(epoch_dev_loss)
        history['dev_acc'].append(epoch_dev_acc)
        history['dev_f1'].append(epoch_dev_f1)
        history['test_loss'].append(epoch_test_loss)
        history['test_acc'].append(epoch_test_acc)
        history['test_f1'].append(epoch_test_f1)

        print(f"\nEpoch {epoch+1:03d}/{epochs} [LR: {current_lr:.6f}]")
        print(f"  Train -> Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2f}% | F1: {epoch_train_f1:.4f}")
        print(f"  Dev   -> Loss: {epoch_dev_loss:.4f} | Acc: {epoch_dev_acc:.2f}% | F1: {epoch_dev_f1:.4f}")
        print(f"  Test  -> Loss: {epoch_test_loss:.4f} | Acc: {epoch_test_acc:.2f}% | F1: {epoch_test_f1:.4f}")

        scheduler.step()

        if epoch_dev_f1 > best_dev_f1:
            best_dev_f1 = epoch_dev_f1
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  >> Dev F1 new high ({best_dev_f1:.4f}), checkpoint saved.")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stop triggered. Dev F1 not improved for {patience} epochs.")
            break

    # 5. 最终测试
    print("\n" + "=" * 60)
    print("Loading best checkpoint for final evaluation...")

    best_model = MELDTrimodalNet(num_classes=NUM_CLASSES).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))

    final_loss, final_acc, final_f1, test_preds, test_labels = evaluate_epoch(
        best_model, test_loader, criterion, device
    )
    print(f"\nBest Dev F1: {best_dev_f1:.4f}")
    print(f"Final Test -> Loss: {final_loss:.4f} | Acc: {final_acc:.2f}% | Weighted F1: {final_f1:.4f}")
    print(classification_report(test_labels, test_preds, target_names=target_names, zero_division=0))

    # 6. 绘图
    actual_epochs = len(history['train_loss'])
    x_axis = range(1, actual_epochs + 1)

    _, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(x_axis, history['train_loss'], label='Train')
    axes[0].plot(x_axis, history['dev_loss'], label='Dev')
    axes[0].plot(x_axis, history['test_loss'], label='Test')
    axes[0].set_title('Loss Curve')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(x_axis, history['train_acc'], label='Train')
    axes[1].plot(x_axis, history['dev_acc'], label='Dev')
    axes[1].plot(x_axis, history['test_acc'], label='Test')
    axes[1].set_title('Accuracy Curve (%)')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(x_axis, history['train_f1'], label='Train')
    axes[2].plot(x_axis, history['dev_f1'], label='Dev')
    axes[2].plot(x_axis, history['test_f1'], label='Test')
    axes[2].set_title('Weighted F1 Curve')
    axes[2].set_xlabel('Epoch')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_trimodal_curves.png'), dpi=300)
    plt.close()

    cm = confusion_matrix(test_labels, test_preds, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Purples',
                xticklabels=target_names, yticklabels=target_names, vmin=0.0, vmax=1.0)
    plt.title(f'MELD Trimodal 7-Class CM (Acc: {final_acc:.2f}% | F1: {final_f1:.4f})')
    plt.savefig(os.path.join(OUTPUT_DIR, 'meld_trimodal_cm.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    train_and_eval()
