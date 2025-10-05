import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv("FPS_vs_BatchSize_for_Excel.csv")

# 设置正方形图像（2.5 × 2.5 英寸）
fig, ax = plt.subplots(figsize=(3.5, 2.5))

# 数据
batch_sizes = df["Batch Size"]
models = df.columns[1:]

# 样式
markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', 'H']
linestyles = ['-', '--', '-.', ':']
colors = plt.cm.tab10.colors

# 绘图
# 绘图
for i, model in enumerate(models):
    label_name = model.replace(".pt", "")
    
    if model in ["SwiftDet.pt", "SwiftDet-s.pt", "SwiftDet-m.pt"]:
        ax.plot(batch_sizes, df[model],
                label=label_name,
                marker='*',
                linestyle='-',                    # 加粗实线
                color=colors[i % len(colors)],
                linewidth=1.5,                     # 更粗
                markersize=4,
                zorder=5)
    else:
        ax.plot(batch_sizes, df[model],
                label=label_name,
                marker=markers[i % len(markers)],
                linestyle=linestyles[i % len(linestyles)],
                color=colors[i % len(colors)],
                linewidth=0.6,
                markersize=2,
                zorder=3)


# 设置坐标轴、字体
ax.set_xlabel("Batch Size", fontsize=8)
ax.set_ylabel("FPS", fontsize=8)
ax.set_xticks(batch_sizes)
ax.tick_params(labelsize=6)  # 缩小坐标刻度字体
ax.grid(True, linestyle='--', linewidth=0.6, color='gray')

# 显示边框
for spine in ax.spines.values():
    spine.set_visible(True)

# 图例设置
legend = ax.legend(loc='lower center',
                   bbox_to_anchor=(0.5, 1.05),
                   ncol=3,
                   fontsize=6,
                   frameon=True)
legend.get_frame().set_linewidth(0.8)
legend.get_frame().set_edgecolor('gray')
legend.get_frame().set_facecolor('white')
legend.get_frame().set_boxstyle('round,pad=0.3')

# 布局调整
plt.tight_layout(rect=[0, 0, 1, 0.95])

# 保存图像
plt.savefig("fps_with_batchsize.pdf", dpi=300, bbox_inches='tight')
plt.savefig("fps_with_batchsize.png", dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
