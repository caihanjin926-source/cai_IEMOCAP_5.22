import os
import torch
import torchaudio
import torchaudio.functional as F_audio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import soundfile as sf

class RAVDESSDataset(Dataset):
    def __init__(self, data_dir, target_sample_rate=16000, max_duration=3.0):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = int(target_sample_rate * max_duration)
        self.file_paths = []
        
        # 递归遍历所有 Actor 文件夹
        for root, _, files in os.walk(data_dir):
            for f in files:
                if f.endswith('.wav'):
                    self.file_paths.append(os.path.join(root, f))
        
        # RAVDESS 8 种情绪映射
        self.emotion_names = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
        
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sample_rate, n_fft=1024, hop_length=512, n_mels=64)
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        
        # SpecAugment
        self.freq_masking = torchaudio.transforms.FrequencyMasking(freq_mask_param=4)
        self.time_masking = torchaudio.transforms.TimeMasking(time_mask_param=8)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        filename = os.path.basename(audio_path)
        
        # RAVDESS 命名规则：Modality-Vocal-Emotion-Intensity-Statement-Repetition-Actor
        # 标签在第 3 位 (index 2)
        parts = filename.split('-')
        label = int(parts[2]) - 1 
        
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        # 🌟 修复内存爆炸：处理立体声的维度问题
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # 单声道: (Time,) -> (1, Time)
        elif waveform.dim() == 2:
            waveform = waveform.t()           # 双声道: (Time, Channels) -> (Channels, Time)
            waveform = waveform.mean(dim=0, keepdim=True) # 求平均强制转换为单声道 -> (1, Time)

     
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        mel_spec = self.amplitude_to_db(self.mel_spectrogram(waveform))
        delta = F_audio.compute_deltas(mel_spec)
        dd = F_audio.compute_deltas(delta)
        
        def norm(t): return (t - t.min()) / (t.max() - t.min() + 1e-6)
        features = torch.stack([norm(mel_spec.squeeze(0)), norm(delta.squeeze(0)), norm(dd.squeeze(0))], dim=0)

        if torch.rand(1).item() > 0.5:
            features = self.freq_masking(features)
            features = self.time_masking(features)

        return features, torch.tensor(label, dtype=torch.long)

def get_dataloaders(data_dir, batch_size=16):
    full_dataset = RAVDESSDataset(data_dir=data_dir)
    
    # 提取所有标签用于数据划分
    all_labels = [int(os.path.basename(p).split('-')[2]) - 1 for p in full_dataset.file_paths]
    
    # 划分训练集和测试集 (80% 训练，20% 测试)
    train_idx, test_idx = train_test_split(
        range(len(full_dataset)), test_size=0.2, random_state=42, stratify=all_labels
    )
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader