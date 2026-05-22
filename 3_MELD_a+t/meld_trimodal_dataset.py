import os
import pandas as pd
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import soundfile as sf

class MELDTrimodalDataset(Dataset):
    def __init__(self, csv_path, audio_dir, text_model_name="roberta-base", target_sr=16000, max_duration=4.0, max_text_len=64, num_classes=7):
        self.audio_dir = audio_dir
        self.target_sr = target_sr
        self.max_length = int(target_sr * max_duration)
        self.num_classes = num_classes

        self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        self.max_text_len = max_text_len

        self.emo_map = {
            'neutral': 0, 'joy': 1, 'sadness': 2,
            'anger': 3, 'surprise': 4, 'fear': 5, 'disgust': 6
        }

        # 7→4 映射：Neutral | Positive(Joy+Surprise) | Neg-Low(Sad+Fear) | Neg-High(Anger+Disgust)
        self.label_remap = None
        if num_classes == 4:
            self.label_remap = {0: 0, 1: 1, 4: 1, 2: 2, 5: 2, 3: 3, 6: 3}
        
        # ---------------------------------------------------------
        # 🌟 终极穿透修复：使用 os.walk 递归深搜所有子目录（完美兼容 dia0、dia1 等嵌套目录）
        # ---------------------------------------------------------
        existing_wavs = {}
        for root, _, files in os.walk(audio_dir):
            for f in files:
                if f.lower().endswith('.wav'):
                    # 无论藏在多深的文件夹，只要名字匹配上就记录它的绝对路径
                    existing_wavs[f.lower()] = os.path.join(root, f)

        # ---------------------------------------------------------
        # 🌟 表头清洗容错
        # ---------------------------------------------------------
        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip().str.lower()
        
        dia_col = 'dialogue_id' if 'dialogue_id' in self.df.columns else 'dia_id'
        utt_col = 'utterance_id' if 'utterance_id' in self.df.columns else 'utt_id'
        emo_col = 'emotion'
        text_col = 'utterance' if 'utterance' in self.df.columns else 'text'

        self.samples = []
        for _, row in self.df.iterrows():
            dia_id = int(row[dia_col])
            utt_id = int(row[utt_col])
            emo = str(row[emo_col]).lower().strip()
            text = str(row[text_col])
            
            # 构造目标小写文件名
            expected_name = f"dia{dia_id}_utt{utt_id}.wav".lower()
            
            # 从全局递归扫描的字典里精准挂载
            if emo in self.emo_map and expected_name in existing_wavs:
                label = self.emo_map[emo]
                if self.label_remap is not None:
                    label = self.label_remap[label]
                self.samples.append({
                    'wav_path': existing_wavs[expected_name],
                    'text': text,
                    'label': label
                })
                
        print(f"✅ MELD 挂载成功 ({os.path.basename(csv_path)}): 共穿透载入 {len(self.samples)} 条有效样本。")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. Text 模态处理
        tokens = self.tokenizer(
            sample['text'],
            padding='max_length',
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt"
        )
        input_ids = tokens['input_ids'].squeeze(0)
        attention_mask = tokens['attention_mask'].squeeze(0)
        
        # 2. Audio 模态处理
        audio_array, sample_rate = sf.read(sample['wav_path'])
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            waveform = waveform.t().mean(dim=0, keepdim=True)

        if sample_rate != self.target_sr:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sr)
            waveform = resampler(waveform)

        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        return {
            'waveform': waveform.squeeze(0),
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': torch.tensor(sample['label'], dtype=torch.long)
        }

def get_meld_dataloaders(train_csv, train_audio_dir, dev_csv, dev_audio_dir, batch_size=8, num_classes=7):
    train_dataset = MELDTrimodalDataset(train_csv, train_audio_dir, num_classes=num_classes)
    dev_dataset = MELDTrimodalDataset(dev_csv, dev_audio_dir, num_classes=num_classes)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, dev_loader