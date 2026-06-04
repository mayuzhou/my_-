"""
随机删除DMSC数据，保留50万行，原始数据212万行，本地跑不动
"""
import pandas as pd

print("==== 加载数据 ====")
df = pd.read_csv('data/DMSC.csv')
print(f"原始行数: {len(df)}")

print("==== 随机抽样50万行 ====")
df_sample = df.sample(n=500000, random_state=42)

print("==== 保存数据 ====")
df_sample.to_csv('data/DMSC_50w.csv', index=False)
print(f"保存完成，保留50万行")
