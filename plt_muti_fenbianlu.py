import os
import pandas as pd
import matplotlib.pyplot as plt

# 根目录路径
base_dir = r"D:\论文\code\FPS_different_resolution"

# 放大图像尺寸：适合SCI论文（双栏宽图）
fig, ax = plt.subplots(figsize=(6.5, 4.5))

# 绘图样式设定
markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', 'H']
linestyles = ['--', '-.', ':']  # 非重点模型用这些
colors = plt.cm.tab10.colors

# 需要加粗实线的模型名
highlight_models = ["SwiftDet", "SwiftDet-m", "SwiftDet-s"]

# 遍历子文件夹并加载数据
for i, folder in enumerate(os.listdir(base_dir)):
    folder_path = os.path.join(base_dir, folder)
    csv_path = os.path.join(folder_path, "fps_resolution_results.csv")
    
    if os.path.isdir(folder_path) and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        # 提取分辨率和FPS数据
        resolutions = [res.split('x')[0] for res in df["Resolution"]]
        fps = df["FPS"]

        # 设置样式：加粗+实线 vs 正常+虚线
        is_highlight = folder in highlight_models
        linewidth = 2 if is_highlight else 1
        linestyle = '-' if is_highlight else linestyles[i % len(linestyles)]

        # 绘制折线图
        ax.plot(resolutions, fps,
                label=folder,
                marker=markers[i % len(markers)],
                linestyle=linestyle,
                color=colors[i % len(colors)],
                linewidth=linewidth,
                markersize=5)

# 坐标轴设置
ax.set_xlabel("Input Resolution (pixels)", fontsize=10)
ax.set_ylabel("FPS", fontsize=10)
ax.grid(True, linestyle='--', linewidth=0.6, color='gray')
ax.set_xticks(resolutions)
ax.set_xticklabels(resolutions, rotation=0, fontsize=9)
ax.tick_params(axis='y', labelsize=9)

# 图例样式优化
legend = ax.legend(loc='lower center',
                   bbox_to_anchor=(0.5, 1.05),
                   ncol=4,
                   fontsize=8,
                   frameon=True)
legend.get_frame().set_linewidth(0.8)
legend.get_frame().set_edgecolor('gray')
legend.get_frame().set_facecolor('white')
legend.get_frame().set_boxstyle('round,pad=0.3')

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.92])

# 保存图像
plt.savefig("fps_resolution_comparison_wide.pdf", dpi=300, bbox_inches='tight')
plt.savefig("fps_resolution_comparison_wide.png", dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
