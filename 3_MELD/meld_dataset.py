import os
import pandas as pd
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import librosa
import numpy as np

class MELDDataset(Dataset):
    def __init__(self, csv_path, audio_dir, target_sample_rate=16000, max_duration=4.0, ext='.mp4'):
        """
        :param csv_path: 对应拆分的 CSV 标签文件路径 (如 train_sent_emo.csv)
        :param audio_dir: 对应拆分的音频文件夹路径 (如 Atrain)
        :param ext: 音频文件后缀。MELD 原版是 .mp4，如果你提取了音频请改成 .wav
        """
        # 读取 CSV 并过滤掉缺少 Dialogue_ID 或 Utterance_ID 的脏数据
        self.df = pd.read_csv(csv_path).dropna(subset=['Dialogue_ID', 'Utterance_ID', 'Emotion'])
        self.audio_dir = audio_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = int(target_sample_rate * max_duration) # MELD 句子普遍较短，设为 4 秒
        self.ext = ext
        
        # MELD 官方 7 分类
        self.emotion_names = ['neutral', 'joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']
        self.emotion_to_idx = {emo: idx for idx, emo in enumerate(self.emotion_names)}
        
        # 预先核对文件是否存在，防止训练中途报错
        self.valid_data = []
        for idx, row in self.df.iterrows():
            dia_id = int(row['Dialogue_ID'])
            utt_id = int(row['Utterance_ID'])
            label_str = row['Emotion'].strip().lower()
            
            # 构建文件路径: Atrain/dia0/dia0_utt0.mp4
            file_name = f"dia{dia_id}_utt{utt_id}{self.ext}"
            file_path = os.path.join(self.audio_dir, f"dia{dia_id}", file_name)
            
            if os.path.exists(file_path) and label_str in self.emotion_to_idx:
                self.valid_data.append((file_path, self.emotion_to_idx[label_str]))
                
        print(f"✅ 从 {os.path.basename(csv_path)} 成功挂载 {len(self.valid_data)} 个有效音频样本。")

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        audio_path, label = self.valid_data[idx]
        
        # 读取音频 (librosa 能自动处理 mp4 中的音频轨)
        try:
            audio_array, sample_rate = librosa.load(audio_path, sr=self.target_sample_rate, mono=True)
            waveform = torch.tensor(audio_array, dtype=torch.float32).unsqueeze(0)
        except Exception as e:
            # 容错机制：万一某个文件损坏，返回全0静音代替，防止训练崩溃
            waveform = torch.zeros((1, self.max_length))

        # 严格切分/填充到固定长度 (4秒 = 64000)
        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        # 返回纯 1D 波形用于 WavLM
        return waveform.squeeze(0), torch.tensor(label, dtype=torch.long)

def get_meld_dataloaders(meld_root, batch_size=16, ext='.wav'):
    """一键获取 MELD 的 Train, Val, Test 三大 DataLoader"""
    
    # 1. 训练集
    train_csv = os.path.join(meld_root, 'train_sent_emo.csv')
    train_dir = os.path.join(meld_root, 'Atrain')
    
    # 2. 验证集 (Dev) -> 对应 Cval
    val_csv = os.path.join(meld_root, 'dev_sent_emo.csv')
    val_dir = os.path.join(meld_root, 'Cval')
    
    # 3. 测试集 -> 对应 Btest
    test_csv = os.path.join(meld_root, 'test_sent_emo.csv')
    test_dir = os.path.join(meld_root, 'Btest')
    
    train_dataset = MELDDataset(train_csv, train_dir, ext=ext)
    val_dataset = MELDDataset(val_csv, val_dir, ext=ext)
    test_dataset = MELDDataset(test_csv, test_dir, ext=ext)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader, test_loader