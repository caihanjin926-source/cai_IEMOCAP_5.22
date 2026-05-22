import os
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import soundfile as sf

class IEMOCAPSimpleDataset(Dataset):
    def __init__(self, data_dir, target_sample_rate=16000, max_duration=4.5):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        # IEMOCAP 句子偏长，统一截断/填充到 4.5 秒 (72000 采样点)
        self.max_length = int(target_sample_rate * max_duration) 
        
        # IEMOCAP 4 分类：neu=0, hap/exc=1, sad=2, ang=3
        self.emo_map = {'neu': 0, 'hap': 1, 'exc': 1, 'sad': 2, 'ang': 3}
        self.file_paths = []
        self.labels = []
        
        # 1. 获取所有 wav 文件路径
        wav_dict = {}
        for session in range(1, 6):
            # 兼容不同版本 IEMOCAP 的音频存放路径
            session_wav_dir = os.path.join(data_dir, f'Session{session}', 'sentences', 'wav')
            if not os.path.exists(session_wav_dir):
                session_wav_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'wav')
                
            for root, _, files in os.walk(session_wav_dir):
                for f in files:
                    if f.endswith('.wav'):
                        wav_dict[f.replace('.wav', '')] = os.path.join(root, f)

        # 2. 从 txt 文件解析标签
        for session in range(1, 6):
            emo_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'EmoEvaluation')
            for txt_file in os.listdir(emo_dir):
                if txt_file.endswith('.txt'):
                    with open(os.path.join(emo_dir, txt_file), 'r') as f:
                        for line in f:
                            if line.startswith('['):
                                parts = line.strip().split('\t')
                                if len(parts) >= 3:
                                    fname = parts[1]
                                    emo = parts[2]
                                    
                                    # 只保留我们需要的 4 个类别
                                    if emo in self.emo_map and fname in wav_dict:
                                        self.file_paths.append(wav_dict[fname])
                                        self.labels.append(self.emo_map[emo])
                                        
        print(f"✅ IEMOCAP 全量数据加载完成，共挂载 {len(self.file_paths)} 条有效 4 分类样本。")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        label = self.labels[idx]
        
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        # 强制单声道，防显存溢出
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.t().mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        # 严格对齐长度
        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        return waveform.squeeze(0), torch.tensor(label, dtype=torch.long)

# 🌟 就是这个函数！确保它乖乖待在文件最底部！
def get_dataloaders(data_dir, batch_size=16):
    full_dataset = IEMOCAPSimpleDataset(data_dir=data_dir)
    all_labels = full_dataset.labels
    
    # 🌟 和 RAVDESS 一模一样：80% 训练，20% 测试，随机打乱分层抽样
    train_idx, test_idx = train_test_split(
        range(len(full_dataset)), test_size=0.2, random_state=42, stratify=all_labels
    )
    
    train_loader = DataLoader(Subset(full_dataset, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(Subset(full_dataset, test_idx), batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader