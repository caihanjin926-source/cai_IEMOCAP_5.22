import os
import re
import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaModel
from tqdm import tqdm

# ================= 1. 路径配置 =================
# 🚨 请根据你的实际情况修改以下路径
IEMOCAP_ROOT = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release"
CSV_PATH = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release\IEMOCAP_Labels\my_iemocap_labels_4class.csv"
SAVE_DIR = r"D:\mobile_test\cai_IEMOCAP_4.8-main\Dataset\IEMOCAP_full_release\text_roberta_features" # 新建一个存放文本特征的文件夹

os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 2. 加载 NLP 大脑 (RoBERTa) =================
print("正在加载 RoBERTa 模型 (首次运行可能会自动下载几百MB的权重)...")
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
model = RobertaModel.from_pretrained('roberta-base').to(device)
model.eval() # 开启评估模式

def extract_text_from_txt(filename):
    """
    根据文件名，去 IEMOCAP 原始文件夹里把对应的台词挖出来
    例如: Ses01F_impro01_F000
    """
    session = f"Session{filename[4]}" # 提取 '1' -> Session1
    dialog_name = filename.rsplit('_', 1)[0] # 提取 Ses01F_impro01
    
    txt_path = os.path.join(IEMOCAP_ROOT, session, "dialog", "transcriptions", f"{dialog_name}.txt")
    
    if not os.path.exists(txt_path):
        return ""

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.startswith(filename):
                # 解析格式: "Ses01F_impro01_F000 [xxx - yyy]: text here"
                parts = line.split(']: ')
                if len(parts) > 1:
                    return parts[1].strip()
    return ""

def main():
    df = pd.read_csv(CSV_PATH)
    
    with torch.no_grad():
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="🚀 离线提取 RoBERTa 文本特征"):
            filename = row.iloc[0]
            save_path = os.path.join(SAVE_DIR, f"{filename}.pt")
            
            # 支持断点续传
            if os.path.exists(save_path):
                continue
                
            # 1. 挖出原始文本
            text = extract_text_from_txt(filename)
            if not text:
                text = "[UNK]" # 如果极个别音频没有文本，给个未知标记防崩溃
                
            # 2. Tokenize 化并送入 GPU
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # 3. 提取特征
            outputs = model(**inputs)
            
            # 我们取 RoBERTa 的 pooler_output (即 [CLS] token 经过一层全连接后的输出，最能代表整句话的句意)
            # 形状: [1, 768] -> 压缩为 [768]
            cls_embedding = outputs.pooler_output.squeeze(0).cpu()
            
            # 4. 保存为 .pt 文件
            torch.save(cls_embedding, save_path)

if __name__ == "__main__":
    main()
    print("\n✅ 所有 5000+ 条音频的文本特征已全部提取完毕！")