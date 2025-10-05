import matplotlib.pyplot as plt
import pandas as pd

# ----------------------
# 数据准备
# ----------------------
# LiteEdgeNet系列
manual_data = {
    'Model': ['SwiftDet-s', 'SwiftDet-m', 'SwiftDet'],
    'mAP@0.5-0.95': [33.6, 38.9, 40.2],
    'FLOPs(G)': [5.3, 7.5, 10.3]
}
df_manual = pd.DataFrame(manual_data)
df_manual['Size'] = df_manual['FLOPs(G)'] * 20

# 其他模型数据
df_other = pd.read_csv('light_weight_object_detectors_template.csv')
df_other = df_other[['Light-weight object detector', 'FLOPs(G)', 'mAP@0.5-0.95']]
df_other['Size'] = df_other['FLOPs(G)'] * 10

# latency 数据
latency_data = {
    'Model': ['SwiftDet-s', 'SwiftDet-m', 'SwiftDet', 'YOLOv3t', 'YOLOv5n',
              'YOLOv6n', 'YOLOv8n', 'YOLOv9n', 'YOLOv10n', 'YOLOv11n', 'YOLOX-tiny'],
    'Latency(ms)': [17.5, 26.4, 32.8, 26.5, 28.5, 26.1, 27.3, 54.5, 31.8, 29.9, 36.9],
    'mAP@0.5-0.95': [33.6, 38.9, 40.2, 33.2, 34.3, 37.5, 37.3, 38.3, 38.5, 39.5, 32.8]
}
df_latency = pd.DataFrame(latency_data)
df_latency['Size'] = (df_latency['mAP@0.5-0.95'] * df_latency['Latency(ms)']) / 13
manual_models_latency = ['SwiftDet-s', 'SwiftDet-m', 'SwiftDet']

# ----------------------
# 创建并列图
# ----------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# 左图：FLOPs vs mAP
# 连线
for i in range(len(df_manual) - 1):
    ax1.plot([df_manual['FLOPs(G)'][i], df_manual['FLOPs(G)'][i + 1]],
             [df_manual['mAP@0.5-0.95'][i], df_manual['mAP@0.5-0.95'][i + 1]],
             'r--', alpha=0.5)

# 自家模型（五角星）
for i, row in df_manual.iterrows():
    ax1.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=row['Size'] * 4, alpha=0.6,
                edgecolors='black', marker='p', color=(1.0, 0.55, 0.0))
    ax1.text(row['FLOPs(G)'] + 0.5, row['mAP@0.5-0.95'] + 0.3, row['Model'],
             fontsize=10, ha='center', va='bottom', fontweight='bold')

# 其他模型（圆形）
cold_colors = [(0.3, 0.6, 0.9), (0.4, 0.7, 1.0), (0.5, 0.8, 0.9),
               (0.6, 0.6, 1.0), (0.4, 0.5, 0.9)]
for i, row in df_other.iterrows():
    color = cold_colors[i % len(cold_colors)]
    ax1.scatter(row['FLOPs(G)'], row['mAP@0.5-0.95'], s=row['Size'] * 4, alpha=0.3,
                edgecolors='black', marker='o', color=color)
    ax1.text(row['FLOPs(G)'], row['mAP@0.5-0.95'] + 0.3, row['Light-weight object detector'],
             fontsize=10, ha='center', va='bottom')

ax1.set_xlabel('FLOPs(G)', fontsize=12)
ax1.set_ylabel('mAP@0.5-0.95', fontsize=12)
ax1.set_xscale('log')
ax1.grid(True, which='both', linestyle='--', alpha=0.3)

# 右图：Latency vs mAP
df_manual_latency = df_latency[df_latency['Model'].isin(manual_models_latency)].sort_values(by='Latency(ms)')
for i in range(len(df_manual_latency) - 1):
    ax2.plot([df_manual_latency.iloc[i]['Latency(ms)'], df_manual_latency.iloc[i + 1]['Latency(ms)']],
             [df_manual_latency.iloc[i]['mAP@0.5-0.95'], df_manual_latency.iloc[i + 1]['mAP@0.5-0.95']],
             'r--', alpha=0.5)

cold_colors2 = [(0.3, 0.6, 0.9), (0.4, 0.7, 1.0), (0.5, 0.8, 0.9),
                (0.6, 0.6, 1.0), (0.4, 0.5, 0.9), (0.2, 0.7, 0.8)]

color_index = 0
for i, row in df_latency.iterrows():
    if row['Model'] in manual_models_latency:
        ax2.scatter(row['Latency(ms)'], row['mAP@0.5-0.95'],
                    s=row['Size'] * 8, color=(1.0, 0.55, 0.0),
                    marker='p', alpha=0.7, edgecolors='black')
        ax2.text(row['Latency(ms)'] + 1.5, row['mAP@0.5-0.95'] + 0.15, row['Model'],
                 fontsize=10, ha='center', va='bottom', fontweight='bold')
    else:
        color = cold_colors2[color_index % len(cold_colors2)]
        ax2.scatter(row['Latency(ms)'], row['mAP@0.5-0.95'],
                    s=row['Size'] * 6, color=color,
                    marker='o', alpha=0.4, edgecolors='black')
        ax2.text(row['Latency(ms)'], row['mAP@0.5-0.95'] + 0.3, row['Model'],
                 fontsize=10, ha='center', va='bottom')
        color_index += 1

ax2.set_xlabel('Latency (ms)', fontsize=12)
ax2.set_ylabel('mAP@0.5-0.95', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.3)

# 调整布局并保存
plt.tight_layout()
plt.savefig('flops_latency_comparison_side_by_side.png', dpi=300, bbox_inches='tight')
plt.show()
