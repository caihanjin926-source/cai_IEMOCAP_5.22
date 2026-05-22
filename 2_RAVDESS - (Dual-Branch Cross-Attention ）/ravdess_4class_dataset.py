import os
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import soundfile as sf

class RAVDESS4ClassDataset(Dataset):
    def __init__(self, data_dir, target_sample_rate=16000, max_duration=3.0):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        # 3秒 * 16000 = 48000 个采样点
        self.max_length = int(target_sample_rate * max_duration) 
        self.file_paths = []
        self.labels = []
        
        # RAVDESS 原始标签规则: 01=Neutral, 02=Calm, 03=Happy, 04=Sad, 05=Angry, 06=Fearful, 07=Disgust, 08=Surprised
        # 🌟 核心过滤与映射：只取最经典的 4 个类别
        # Neutral->0, Happy->1, Sad->2, Angry->3
        self.emotion_map = {1: 0, 3: 1, 4: 2, 5: 3}
        
        for root, _, files in os.walk(data_dir):
            for f in files:
                if f.endswith('.wav'):
                    parts = f.split('-')
                    orig_label = int(parts[2])
                    
                    # 只有这 4 个情绪才会被加入训练集
                    if orig_label in self.emotion_map:
                        self.file_paths.append(os.path.join(root, f))
                        self.labels.append(self.emotion_map[orig_label])
                        
        print(f"✅ 成功过滤 4 分类数据，共挂载 {len(self.file_paths)} 条有效样本。")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        label = self.labels[idx]
        
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.t().mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        return waveform.squeeze(0), torch.tensor(label, dtype=torch.long)

def get_4class_dataloaders(data_dir, batch_size=16):
    full_dataset = RAVDESS4ClassDataset(data_dir=data_dir)
    all_labels = full_dataset.labels
    
    # 依然保持严谨的 80% 训练，20% 测试分层抽样
    train_idx, test_idx = train_test_split(
        range(len(full_dataset)), test_size=0.2, random_state=42, stratify=all_labels
    )
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader