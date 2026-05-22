import os
import pandas as pd
import torch
from transformers import MobileBertTokenizer, MobileBertModel
from tqdm import tqdm

# ================= 1. 路径配置 =================
IEMOCAP_ROOT = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release"
CSV_PATH = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release\IEMOCAP_Labels\my_iemocap_labels_4class.csv"
SAVE_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release\text_mobilebert_features" 

os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 2. 换装 MobileBERT =================
print("正在加载 MobileBERT 模型...")
# 使用轻量级 MobileBERT
tokenizer = MobileBertTokenizer.from_pretrained('google/mobilebert-uncased')
model = MobileBertModel.from_pretrained('google/mobilebert-uncased').to(device)
model.eval()

def extract_text_from_txt(filename):
    session = f"Session{filename[4]}"
    dialog_name = filename.rsplit('_', 1)[0]
    txt_path = os.path.join(IEMOCAP_ROOT, session, "dialog", "transcriptions", f"{dialog_name}.txt")
    if not os.path.exists(txt_path): return ""
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith(filename):
                parts = line.split(']: ')
                if len(parts) > 1: return parts[1].strip()
    return ""

def main():
    df = pd.read_csv(CSV_PATH)
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="🚀 提取 MobileBERT 文本特征"):
            filename = row.iloc[0]
            save_path = os.path.join(SAVE_DIR, f"{filename}.pt")
            if os.path.exists(save_path): continue
                
            text = extract_text_from_txt(filename)
            if not text: text = "[UNK]"
                
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            
            # 🌟 MobileBERT 的 pooler_output 维度是 512
            cls_embedding = outputs.pooler_output.squeeze(0).cpu()
            torch.save(cls_embedding, save_path)

if __name__ == "__main__":
    main()