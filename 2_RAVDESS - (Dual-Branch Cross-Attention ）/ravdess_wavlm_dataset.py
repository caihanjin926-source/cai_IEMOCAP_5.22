import os
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import soundfile as sf

class RAVDESSDataset(Dataset):
    def __init__(self, data_dir, target_sample_rate=16000, max_duration=3.0):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        # 3秒 * 16000 = 48000 个采样点
        self.max_length = int(target_sample_rate * max_duration) 
        self.file_paths = []
        
        for root, _, files in os.walk(data_dir):
            for f in files:
                if f.endswith('.wav'):
                    self.file_paths.append(os.path.join(root, f))
        
        self.emotion_names = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        filename = os.path.basename(audio_path)
        
        # 解析标签
        parts = filename.split('-')
        label = int(parts[2]) - 1 
        
        # 1. 极速读取音频
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        # 2. 统一转换为单声道 (防双声道内存爆炸)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.t().mean(dim=0, keepdim=True)

        # 3. WavLM 强制要求的 16kHz 重采样
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        # 4. 严格切分/填充到 48000 长度
        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        # 🌟 核心改变：直接去除伪维度，返回纯 1D 波形 (48000,)
        return waveform.squeeze(0), torch.tensor(label, dtype=torch.long)

def get_dataloaders(data_dir, batch_size=16):
    full_dataset = RAVDESSDataset(data_dir=data_dir)
    all_labels = [int(os.path.basename(p).split('-')[2]) - 1 for p in full_dataset.file_paths]
    
    train_idx, test_idx = train_test_split(
        range(len(full_dataset)), test_size=0.2, random_state=42, stratify=all_labels
    )
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader