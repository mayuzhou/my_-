"""
使用 SnowNLP 对短评进行情感极性评分
计算电影评分与评论情感极性的皮尔逊相关系数
"""

import pandas as pd
from snownlp import SnowNLP
from tqdm import tqdm
import jisuan_R

# 只加载需要的列
print("==== 加载数据 ====")
df = pd.read_csv('data/DMSC.csv', usecols=['Star', 'Comment'])
print(f"原始数据共 {len(df)} 条评论")

"""
# 随机抽样10000条
print("==== 随机抽样 ====")
df = df.sample(n=10000, random_state=42)
print(f"抽样后共 {len(df)} 条评论")
"""

# 情感分析
print("==== 情感极性评分 ====")
tqdm.pandas(desc="情感极性评分")
df['情感极性'] = df['Comment'].progress_apply(lambda x: SnowNLP(str(x)).sentiments)

print("==== 计算相关系数 ====")
jisuan_R.calculate_corr(df, 'Star', '情感极性')
