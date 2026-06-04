import pandas as pd #数据处理
import matplotlib.pyplot as plt #画图
import jisuan_R # 自定义函数可复用的计算皮尔逊相关系数的函数
#设置中文显示，一定要在画图之前设置，不然就只显示方框
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
#加载数据
df = pd.read_csv('data/douban_top250_movies.csv')
#原始数据的日期显示是2025-06-01（例），取前4位就是年份
df['年份'] = df['release_date'].str[:4].astype(int)  #先提取字符串前四位，然后转为整数型
#读取国家列，取第一个国家
df['国家'] = df['countries'].str.split('/').str[0].str.strip()
#读取题材列，取第一个题材
df['题材'] = df['genres'].str.replace('"', '').str.split(',').str[0].str.strip()
#年份变成年代
def get_decade(year):
    return f"{int(year // 10 * 10)}s"
#对上面的读取存到df['年代']列中
df['年代'] = df['年份'].apply(get_decade)
# 按国家分组，计算平均评分，升序排列
# ====技术点一①=====
country_avg = df.groupby('国家')['rating'].mean().sort_values(ascending=True)
country_top10 = country_avg.tail(10)
plt.figure()
plt.barh(country_top10.index, country_top10.values, color='steelblue')
plt.xlabel('平均评分')
plt.title('不同国家的平均评分（Top 10）')
for i, v in enumerate(country_top10.values):
    plt.text(v + 0.01, i, f'{v:.2f}', va='center')
plt.savefig('data/low_guojia.png')
plt.close()

decade_avg = df.groupby('年代')['rating'].mean()
plt.figure()
plt.bar(decade_avg.index, decade_avg.values, color='coral')
plt.xlabel('年代')
plt.ylabel('平均评分')
plt.title('不同年代的平均评分')
for i, v in enumerate(decade_avg.values):
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center')
plt.savefig('data/low_niandai.png')
plt.close()

genre_avg = df.groupby('题材')['rating'].mean().sort_values(ascending=True)
genre_top10 = genre_avg.tail(10)
plt.figure()
plt.barh(genre_top10.index, genre_top10.values, color='seagreen')
plt.xlabel('平均评分')
plt.title('不同题材的平均评分（Top 10）')
for i, v in enumerate(genre_top10.values):
    plt.text(v + 0.01, i, f'{v:.2f}', va='center')
plt.savefig('data/low_ticai.png')
plt.close()

jisuan_R.calculate_corr(df, 'rating', 'total_ratings')
