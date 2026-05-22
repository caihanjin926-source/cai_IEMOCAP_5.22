import os
import torch
import torchaudio
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import numpy as np
from transformers import WavLMModel, MobileBertModel, AutoTokenizer
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

class IEMOCAPDataset(Dataset):
    def __init__(self, data_dir, sessions_to_use, target_sample_rate=16000, max_duration=4.5):
        self.data_dir = data_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = int(target_sample_rate * max_duration) 
        self.emo_map = {'neu': 0, 'hap': 1, 'exc': 1, 'sad': 2, 'ang': 3}
        
        self.file_paths, self.labels, self.transcriptions = [], [], []
        
        # 1. 扫描 wav 文件
        wav_dict = {}
        for session in sessions_to_use:
            for sub_dir in ['sentences/wav', 'dialog/wav']:
                search_dir = os.path.join(data_dir, f'Session{session}', sub_dir)
                if os.path.exists(search_dir):
                    for root, _, files in os.walk(search_dir):
                        for f in files:
                            if f.endswith('.wav'):
                                wav_dict[f.replace('.wav', '')] = os.path.join(root, f)

        # 2. 解析标签与转录
        for session in sessions_to_use:
            emo_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'EmoEvaluation')
            transcript_dict = self._load_transcripts(data_dir, session)
            
            if not os.path.exists(emo_dir): continue
            
            for txt_file in os.listdir(emo_dir):
                if not txt_file.endswith('.txt'): continue
                with open(os.path.join(emo_dir, txt_file), 'r') as f:
                    for line in f:
                        if line.startswith('['):
                            parts = line.strip().split('\t')
                            if len(parts) >= 3:
                                fname, emo = parts[1], parts[2]
                                if emo in self.emo_map and fname in wav_dict:
                                    self.file_paths.append(wav_dict[fname])
                                    self.labels.append(self.emo_map[emo])
                                    self.transcriptions.append(transcript_dict.get(fname, ""))
                                        
        # 模型延迟加载占位
        self.wavlm_model = None
        self.mobilebert_model = None
        self.mobilebert_tokenizer = None

        # 🌟 提速：原生的 torchaudio 转换器，抛弃 librosa
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000, n_mels=128, n_fft=1024, hop_length=256, f_min=20, f_max=8000
        )
        self.db_transform = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80)
        
    def _load_transcripts(self, data_dir, session):
        transcript_dict = {}
        transcript_dir = os.path.join(data_dir, f'Session{session}', 'dialog', 'transcriptions')
        if not os.path.exists(transcript_dir): return transcript_dict
        
        for txt_file in os.listdir(transcript_dir):
            if not txt_file.endswith('.txt'): continue
            with open(os.path.join(transcript_dir, txt_file), 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if ':' in line:
                        parts = line.split(':', 1)
                        if len(parts) == 2:
                            key_part = parts[0].strip().split('[')[0].strip()
                            transcript_dict[key_part] = parts[1].strip()
        return transcript_dict
    
    def _init_models(self, device='cuda'):
        if self.wavlm_model is None:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                self.wavlm_model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True).to(device).eval()
                self.mobilebert_tokenizer = AutoTokenizer.from_pretrained("google/mobilebert-uncased", local_files_only=True)
                self.mobilebert_model = MobileBertModel.from_pretrained("google/mobilebert-uncased", local_files_only=True).to(device).eval()
            except Exception as e:
                print(f"⚠️ 模型初始化失败: {e}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        self._init_models()
        
        # 🌟 修复：使用 soundfile 读取，完美绕过 torchaudio 的底层解码器 bug
        audio_array, sample_rate = sf.read(self.file_paths[idx])
        waveform = torch.tensor(audio_array, dtype=torch.float32)
        
        # 强制转换为单声道 [1, T]
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            # 如果是双声道，取平均变单声道
            waveform = waveform.t().mean(dim=0, keepdim=True)
        if sample_rate != self.target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.target_sample_rate)

        if waveform.shape[1] > self.max_length:
            waveform = waveform[:, :self.max_length]
        else:
            waveform = F.pad(waveform, (0, self.max_length - waveform.shape[1]))

        wavlm_feature = self._extract_wavlm_feature(waveform)
        spectrogram = self._generate_spectrogram(waveform).to(device=wavlm_feature.device)
        text_feature = self._extract_text_feature(self.transcriptions[idx])
        
        return wavlm_feature, spectrogram, text_feature, self.labels[idx]
    
    def _extract_wavlm_feature(self, waveform):
        if self.wavlm_model is None: return torch.zeros(768, 100)
        with torch.no_grad():
            waveform_batch = waveform.to(next(self.wavlm_model.parameters()).device)
            outputs = self.wavlm_model(waveform_batch)
            wavlm_feature = outputs.last_hidden_state.squeeze(0).transpose(0, 1)  # [768, T']
            
            # 统一时序维度
            if wavlm_feature.shape[1] > 100:
                wavlm_feature = wavlm_feature[:, :100]
            elif wavlm_feature.shape[1] < 100:
                wavlm_feature = F.interpolate(wavlm_feature.unsqueeze(0), size=100, mode='linear', align_corners=False).squeeze(0)
        return wavlm_feature

    def _generate_spectrogram(self, waveform):
        """🌟 彻底抛弃 Librosa，使用纯 Tensor 计算，极速生成 3 通道图谱"""
        # 1. Log-Mel
        mel = self.mel_transform(waveform)
        log_mel = self.db_transform(mel).squeeze(0) # [128, T]
        
        # 2. Delta & Delta-Delta
        delta = torchaudio.functional.compute_deltas(log_mel)
        delta2 = torchaudio.functional.compute_deltas(delta)
        
        spectrogram = torch.stack([log_mel, delta, delta2], dim=0) # [3, 128, T]
        
        # 通道独立归一化
        for c in range(3):
            spectrogram[c] = (spectrogram[c] - spectrogram[c].mean()) / (spectrogram[c].std() + 1e-8)
            
        # 空间对齐至 128x128
        if spectrogram.shape[2] > 128:
            spectrogram = spectrogram[:, :, :128]
        elif spectrogram.shape[2] < 128:
            spectrogram = F.pad(spectrogram, (0, 128 - spectrogram.shape[2]))
            
        return spectrogram
    
    def _extract_text_feature(self, transcription):
        if not transcription or self.mobilebert_model is None: return torch.zeros(512)
        with torch.no_grad():
            inputs = self.mobilebert_tokenizer(transcription, return_tensors="pt", max_length=128, truncation=True, padding='max_length')
            inputs = {k: v.to(next(self.mobilebert_model.parameters()).device) for k, v in inputs.items()}
            outputs = self.mobilebert_model(**inputs)
            text_feature = outputs.pooler_output.squeeze(0)
            text_feature = (text_feature - text_feature.mean()) / (text_feature.std() + 1e-8)
        return text_feature

class CachedIEMOCAPDataset(IEMOCAPDataset):
    def __init__(self, data_dir, sessions_to_use, cache_dir=None, **kwargs):
        super().__init__(data_dir, sessions_to_use, **kwargs)
        self.cache_dir = cache_dir or os.path.join(data_dir, 'feature_cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        self._precompute_features()
    
    def _precompute_features(self):
        print(f"🔄 检查特征缓存... 目录: {self.cache_dir}")
        self._init_models()
        for idx in tqdm(range(len(self.file_paths)), desc="缓存进度"):
            cache_path = os.path.join(self.cache_dir, f'feature_{idx:05d}.pt')
            if not os.path.exists(cache_path):
                w, s, t, l = super().__getitem__(idx)
                torch.save({'wavlm': w.cpu(), 'spectrogram': s.cpu(), 'text': t.cpu(), 'label': l}, cache_path)
    
    def __getitem__(self, idx):
        cache_path = os.path.join(self.cache_dir, f'feature_{idx:05d}.pt')
        data = torch.load(cache_path, weights_only=False) # 适配高版本 PyTorch
        return data['wavlm'], data['spectrogram'], data['text'], data['label']

def get_iemocap_single_fold_dataloaders(data_dir, test_session=5, batch_size=16, use_cache=True):
    train_sessions = [s for s in range(1, 6) if s != test_session]
    if use_cache:
        train_dataset = CachedIEMOCAPDataset(data_dir, train_sessions, os.path.join(data_dir, 'feature_cache', f'train_sess_{test_session}'))
        test_dataset = CachedIEMOCAPDataset(data_dir, [test_session], os.path.join(data_dir, 'feature_cache', f'test_sess_{test_session}'))
    else:
        train_dataset = IEMOCAPDataset(data_dir, train_sessions)
        test_dataset = IEMOCAPDataset(data_dir, [test_session])
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader