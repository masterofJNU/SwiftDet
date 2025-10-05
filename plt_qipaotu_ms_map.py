import matplotlib.pyplot as plt
import pandas as pd

# 模型数据
data = {
    'Model': ['SlimDet-s', 'SlimDet-m', 'SlimDet', 'YOLOv3t', 'YOLOv5n', 
              'YOLOv6n', 'YOLOv8n', 'YOLOv9n', 'YOLOv10n', 'YOLOv11n', 'YOLOX-tiny'],
    'Latency(ms)': [17.5, 26.4, 32.8, 26.5, 28.5, 26.1, 27.3, 54.5, 31.8, 29.9, 36.9],
    'mAP@0.5-0.95': [33.6, 38.9, 40.2, 33.2, 34.3, 37.5, 37.3, 38.3, 38.5, 39.5, 32.8]
}

df = pd.DataFrame(data)
df['Size'] = df['mAP@0.5-0.95'] * 4

# 创建图表
fig, ax = plt.subplots(figsize=(16, 12))

# 手动模型
manual_models = ['SlimDet-s', 'SlimDet-m', 'SlimDet']
df_manual = df[df['Model'].isin(manual_models)].sort_values(by='Latency(ms)')

# 连线
for i in range(len(df_manual) - 1):
    ax.plot(
        [df_manual.iloc[i]['Latency(ms)'], df_manual.iloc[i + 1]['Latency(ms)']],
        [df_manual.iloc[i]['mAP@0.5-0.95'], df_manual.iloc[i + 1]['mAP@0.5-0.95']],
        'r--', alpha=0.5
    )

# 颜色列表
cold_colors = [
    (0.3, 0.6, 0.9),
    (0.4, 0.7, 1.0),
    (0.5, 0.8, 0.9),
    (0.6, 0.6, 1.0),
    (0.4, 0.5, 0.9),
    (0.2, 0.7, 0.8),
    (0.3, 0.4, 0.9),
    (0.5, 0.5, 1.0)
]

color_index = 0
for i, row in df.iterrows():
    if row['Model'] in manual_models:
        ax.scatter(row['Latency(ms)'], row['mAP@0.5-0.95'],
                   s=row['Size'] * 8, color=(1.0, 0.55, 0.0),
                   marker='p', alpha=0.7, edgecolors='black')
        # 加粗字体标签
        ax.text(row['Latency(ms)'] + 0.8, row['mAP@0.5-0.95'] + 0.15, row['Model'],
                fontsize=10, ha='center', va='bottom', fontweight='bold')
    else:
        color = cold_colors[color_index % len(cold_colors)]
        ax.scatter(row['Latency(ms)'], row['mAP@0.5-0.95'],
                   s=row['Size'] * 6, color=color,
                   marker='o', alpha=0.4, edgecolors='black')
        color_index += 1
        # 默认字体标签
        ax.text(row['Latency(ms)'] + 0.8, row['mAP@0.5-0.95'] + 0.3, row['Model'],
                fontsize=10, ha='center', va='bottom')

# 轴标签
ax.set_xlabel('Latency (ms)', fontsize=14)
ax.set_ylabel('mAP@0.5-0.95', fontsize=14)

plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('latency_vs_map_bold_mymodel.png', dpi=300)
plt.show()
