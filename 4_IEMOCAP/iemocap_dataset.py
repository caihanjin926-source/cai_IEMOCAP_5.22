import os
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import soundfile as sf

class IEMOCAPDataset(Dataset):
    def __init__(self, data_dir, sessions_to_use, target_sample_rate=16000, max_duration=4.5):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        # IEMOCAP 句子偏长，截断/填充到 4.5 秒 (72000 个采样点)
        self.max_length = int(target_sample_rate * max_duration) 
        
        # 经典的 IEMOCAP 4 分类：合并了 hap 和 exc
        self.emo_map = {'neu': 0, 'hap': 1, 'exc': 1, 'sad': 2, 'ang': 3}
        
        self.file_paths = []
        self.labels = []
        
        # 1. 扫描所有 wav 文件的绝对路径，建立字典提速
        wav_dict = {}
        for session in sessions_to_use:
            # IEMOCAP 的音频通常在 dialog/wav 或者 sentences/wav 下
            session_wav_dir = os.path.join(data_dir, f'Session{session}', 'sentences', 'wav')
            if not os.path.exists(session_wav_dir):
                session_wav_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'wav')
                
            for root, _, files in os.walk(session_wav_dir):
                for f in files:
                    if f.endswith('.wav'):
                        wav_dict[f.replace('.wav', '')] = os.path.join(root, f)

        # 2. 解析 EmoEvaluation 下的 txt 标签文件
        for session in sessions_to_use:
            emo_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'EmoEvaluation')
            for txt_file in os.listdir(emo_dir):
                if txt_file.endswith('.txt'):
                    with open(os.path.join(emo_dir, txt_file), 'r') as f:
                        for line in f:
                            # 提取形如: [6.2900 - 8.2300]	Ses01F_impro01_F000	neu	...
                            if line.startswith('['):
                                parts = line.strip().split('\t')
                                if len(parts) >= 3:
                                    fname = parts[1]
                                    emo = parts[2]
                                    
                                    # 只有在 4分类字典里，并且音频文件确实存在的才加入
                                    if emo in self.emo_map and fname in wav_dict:
                                        self.file_paths.append(wav_dict[fname])
                                        self.labels.append(self.emo_map[emo])
                                        
        print(f"✅ 成功加载 Session {sessions_to_use}，共 {len(self.file_paths)} 条有效 4 分类样本。")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        label = self.labels[idx]
        
        audio_array, sample_rate = sf.read(audio_path)
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        # IEMOCAP 经常有立体声，强制平均转单声道防显存爆炸
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.t().mean(dim=0, keepdim=True)

        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        # 严格截断与填充
        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        return waveform.squeeze(0), torch.tensor(label, dtype=torch.long)

# ==========================================
# 🚀 给极速单折训练用的加载器
# ==========================================
def get_iemocap_single_fold_dataloaders(data_dir, test_session=5, batch_size=16):
    """固定使用 test_session 作为测试集，其余 4 个 Session 作为训练集"""
    train_sessions = [s for s in range(1, 6) if s != test_session]
    
    train_dataset = IEMOCAPDataset(data_dir, sessions_to_use=train_sessions)
    test_dataset = IEMOCAPDataset(data_dir, sessions_to_use=[test_session])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

# # ==========================================
# # 🚀 给未来 5 折 LOSO 训练用的加载器 (备用)
# # ==========================================
# def get_iemocap_loso_dataloaders(data_dir, test_session, batch_size=16):
#     """和上面逻辑一样，留着名字方便你以后跑 5 折时调用"""
#     return get_iemocap_single_fold_dataloaders(data_dir, test_session, batch_size)