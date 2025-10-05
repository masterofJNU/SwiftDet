import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 手动输入的模型数据
manual_data = {
    'Model': ['SwiftDet-s', 'SwiftDet-m', 'SwiftDet'],
    'mAP@0.5-0.95': [33.6, 38.9, 40.2],  # 精度
    'FLOPs(G)': [5.3, 7.5, 10.3]  # 计算量
}

# 将手动数据转换为DataFrame
df_manual = pd.DataFrame(manual_data)

# 从CSV文件中读取其他模型数据
df_other = pd.read_csv('light_weight_object_detectors_template.csv')

# 只保留需要的列（Model, Parameters, Accuracy）
df_other = df_other[['Light-weight object detector', 'FLOPs(G)', 'mAP@0.5-0.95']]

# 为每个 DataFrame 添加 Size 列
df_manual['Size'] = df_manual['FLOPs(G)'] * 20  # 计算气泡大小，越大越明显
df_other['Size'] = df_other['FLOPs(G)'] * 10  # 其他模型的气泡稍小

# 创建图表
fig, ax = plt.subplots(figsize=(16, 12))

# 绘制手动输入的模型的虚线连接
for i in range(len(df_manual) - 1):
    ax.plot([df_manual['FLOPs(G)'][i], df_manual['FLOPs(G)'][i + 1]], 
            [df_manual['mAP@0.5-0.95'][i], df_manual['mAP@0.5-0.95'][i + 1]], 'r--', alpha=0.5)

# 绘制手动数据的气泡（五角星标识）
for i, row in df_manual.iterrows():
    marker = 'p'  # 五角星标识
    your_model_color = (1.0, 0.55, 0.0)  # 随机颜色选择
    size = row['Size'] * 4 # 计算气泡大小
    
    # 绘制气泡
    ax.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=size, alpha=0.6, 
               edgecolors='black', marker=marker, color=your_model_color)
    # 添加文本标签（模型名称），确保文本不被气泡遮挡
    ax.text(row['FLOPs(G)'] + 0.5, row['mAP@0.5-0.95']+0.3, row['Model'], fontsize=10, ha='center', va='bottom',fontweight='bold')

# 绘制其他数据的气泡（圆形标识）
for i, row in df_other.iterrows():
    marker = 'o'  # 圆形标识
    cold_colors = [
    (0.3, 0.6, 0.9),
    (0.4, 0.7, 1.0),
    (0.5, 0.8, 0.9),
    (0.6, 0.6, 1.0),
    (0.4, 0.5, 0.9)
]
    color = cold_colors[i % len(cold_colors)]  # 随机颜色选择
    size = row['Size'] * 4  # 计算气泡大小
    
    # 绘制气泡
    ax.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=size, alpha=0.3, 
               edgecolors='black', marker=marker, color=color)
    # 添加文本标签（模型名称），确保文本不被气泡遮挡
    ax.text(row['FLOPs(G)'], row['mAP@0.5-0.95'] + 0.3, row['Light-weight object detector'], 
            fontsize=10, ha='center', va='bottom')

# 设置坐标轴标签
ax.set_xlabel('FLOPs(G)', fontsize=14)
ax.set_ylabel('mAP@0.5-0.95', fontsize=14)

# 设置坐标轴范围
ax.set_xscale('log')  # 使用对数坐标
ax.set_yscale('linear')  # 精度为线性坐标

plt.grid(True, which='both', linestyle='--', color='gray', alpha=0.3)

plt.savefig('plt_qipaotu_biaoshi.png',dpi=300,bbox_inches='tight')


# 显示图表
plt.grid(True)
plt.show()
