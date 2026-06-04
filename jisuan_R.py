"""
评分与评价人数关联性分析，计算皮尔逊相关系数
"""
import pandas as pd

def calculate_corr(df, col1='rating', col2='total_ratings'):
    """
    计算两列的皮尔逊相关系数
    
    参数:
        df: 数据框
        col1: 第一列名（默认rating）
        col2: 第二列名（默认total_ratings）
    """
    print("数据加载成功，共", len(df), "条记录")
    
    corr = df[col1].corr(df[col2])
    print(f"\n{col1} 与 {col2} 的皮尔逊相关系数: {corr:.4f}")
    
    if abs(corr) < 0.3:
        print("结论：弱相关")
    elif abs(corr) < 0.7:
        print("结论：中等相关")
    else:
        print("结论：强相关")
    
    return corr


