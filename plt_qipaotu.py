import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 手动输入的模型数据
manual_data = {
    'Model': ['LiteEdgeNet-0.9G', 'LiteEdgeNet-s', 'LiteEdgeNet-m', 'LiteEdgeNet-l'],
    'mAP@0.5-0.95': [22.1, 27.26, 38.9, 40.2],  # 精度
    'FLOPs(G)': [0.9, 2.69, 7.5, 10.3]  # 计算量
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
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制手动输入的模型的虚线连接
for i in range(len(df_manual) - 1):
    ax.plot([df_manual['FLOPs(G)'][i], df_manual['FLOPs(G)'][i + 1]], 
            [df_manual['mAP@0.5-0.95'][i], df_manual['mAP@0.5-0.95'][i + 1]], 'r--', alpha=0.5)

# 绘制手动数据的气泡（五角星标识）
for i, row in df_manual.iterrows():
    marker = 'p'  # 五角星标识
    color = np.random.choice(['orange', 'blue', 'green', 'purple'])  # 随机颜色选择
    size = row['Size'] * 5 # 计算气泡大小
    
    # 绘制气泡
    ax.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=size, alpha=0.6, 
               edgecolors='black', marker=marker, color=color)

# 绘制其他数据的气泡（圆形标识）
for i, row in df_other.iterrows():
    marker = 'o'  # 圆形标识
    color = np.random.choice(['red', 'yellow', 'cyan', 'pink'])  # 随机颜色选择
    size = row['Size'] * 4 # 计算气泡大小
    
    # 绘制气泡
    ax.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=size, alpha=0.6, 
               edgecolors='black', marker=marker, color=color)

# 设置坐标轴标签
ax.set_xlabel('FLOPs(G)', fontsize=14)
ax.set_ylabel('mAP@0.5-0.95', fontsize=14)

# 设置坐标轴范围
ax.set_xscale('log')  # 使用对数坐标
ax.set_yscale('linear')  # 精度为线性坐标

# 设置标题
ax.set_title('Model Performance on Custom Dataset', fontsize=16)

# 显示图表
plt.grid(True)
plt.show()
