import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, TensorDataset
import time
import numpy as np

print("==== 检查运行环境 ====")
print(f"GPU 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True  # 优化GPU性能
else:
    print("使用 CPU")
    device = torch.device("cpu")

# 加载模型
print("==== 加载模型 ====")
model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True).to(device)
model.eval()  # 设置为评估模式

print("==== 处理数据 ====")
file_path = 'data/DMSC_50w.csv'
batch_size = 64  # 增大批处理大小
max_length = 512

# 读取数据
print("读取CSV文件...")
df = pd.read_csv(file_path, usecols=['Star', 'Comment'])
df['Comment'] = df['Comment'].fillna('').astype(str)
print(f"总数据量: {len(df)} 条")

ratings = df['Star'].tolist()
comments = df['Comment'].tolist()

# 分批编码和处理
sentiments = []
total_batches = (len(comments) + batch_size - 1) // batch_size

print(f"开始处理，批大小: {batch_size}，总批次数: {total_batches}")
start_time = time.time()

for i in range(0, len(comments), batch_size):
    batch_comments = comments[i:i+batch_size]
    
    # 编码
    inputs = tokenizer(batch_comments, return_tensors="pt", padding=True, 
                       truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 推理
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        scores = torch.sum(probs * torch.tensor([1,2,3,4,5]).to(device), dim=1)
        sentiments.extend(scores.cpu().numpy().tolist())
    
    # 显示进度
    if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(comments):
        processed = min(i + batch_size, len(comments))
        elapsed = time.time() - start_time
        speed = processed / elapsed
        print(f"进度: {processed}/{len(comments)} ({processed/len(comments)*100:.1f}%) "
              f"耗时: {elapsed:.1f}秒, 速度: {speed:.1f}条/秒")

total_time = time.time() - start_time
print(f"\n==== 处理完成 ====")
print(f"总耗时: {total_time:.1f}秒")
print(f"平均速度: {len(comments)/total_time:.1f}条/秒")

print("==== 计算相关系数 ====")
r, p = pearsonr(ratings, sentiments)
print(f"样本量: {len(ratings)}")
print(f"相关系数 r = {r:.4f}")
print(f"p值 = {p:.4e}")