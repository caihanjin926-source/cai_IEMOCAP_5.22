import os
import torch
import torchaudio
import torchaudio.functional as F_audio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import soundfile as sf

class EmoDBDataset(Dataset):
    def __init__(self, data_dir, target_sample_rate=16000, max_duration=3.0):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = int(target_sample_rate * max_duration)
        
        self.file_paths = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.wav')
        ]
        
        self.emotion_map = {'W': 0, 'L': 1, 'E': 2, 'A': 3, 'F': 4, 'T': 5, 'N': 6}
        
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sample_rate, n_fft=1024, hop_length=512, n_mels=64)
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()
        
        # === 新增：SpecAugment 数据增强器 ===
        # 随机遮挡最多 8 个频带，和最多 10 个时间步
        self.freq_masking = torchaudio.transforms.FrequencyMasking(freq_mask_param=4)
        self.time_masking = torchaudio.transforms.TimeMasking(time_mask_param=5)
    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        filename = os.path.basename(audio_path)
        emotion_char = filename[5] 
        label = self.emotion_map[emotion_char]

        # 1. 读取音频并转换为张量
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # 2. 重采样与截断/填充
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            pad_length = self.max_length - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad_length))

        # 3. 提取静态梅尔频谱 [1, 64, T]
        mel_spec = self.amplitude_to_db(self.mel_spectrogram(waveform))
        
        # 4. 计算一阶差分和二阶差分 [1, 64, T]
        delta = F_audio.compute_deltas(mel_spec)
        delta_delta = F_audio.compute_deltas(delta)
        
        # 5. 定义独立归一化函数
        def normalize_channel(tensor):
            min_val = tensor.min()
            max_val = tensor.max()
            return (tensor - min_val) / (max_val - min_val + 1e-6)

        # 6. 独立归一化并去掉 batch 维度 -> [64, T]
        mel_norm = normalize_channel(mel_spec.squeeze(0))
        delta_norm = normalize_channel(delta.squeeze(0))
        dd_norm = normalize_channel(delta_delta.squeeze(0))

        # 7. 堆叠成真正的三通道 "RGB" 动态特征图 -> [3, 64, T]
        final_features = torch.stack([mel_norm, delta_norm, dd_norm], dim=0)

        # === 新增：只在训练阶段依概率进行 SpecAugment ===
        # 我们用一个简单的随机数，让它有 50% 的概率被“打码”
        if torch.rand(1).item() > 0.5:
            # SpecAugment 要求输入维度是 [..., Freq, Time]，正好契合我们的 [3, 64, T]
            final_features = self.freq_masking(final_features)
            final_features = self.time_masking(final_features)

        return final_features, torch.tensor(label, dtype=torch.long)

# ==========================================
# 供外部调用的数据加载函数
# ==========================================
def get_dataloaders(data_dir, batch_size=16):
    emodb_wav_dir = os.path.join(data_dir, "wav") if os.path.exists(os.path.join(data_dir, "wav")) else data_dir
    full_dataset = EmoDBDataset(data_dir=emodb_wav_dir)
    all_labels = [full_dataset.emotion_map[os.path.basename(p)[5]] for p in full_dataset.file_paths]

    train_idx, test_idx = train_test_split(
        range(len(full_dataset)), test_size=0.2, random_state=42, stratify=all_labels 
    )

    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size, shuffle=False)

    return train_loader, test_loader