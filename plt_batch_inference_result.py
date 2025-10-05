import pandas as pd
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv("FPS_vs_BatchSize_for_Excel.csv")

# 设置图像大小（3.5英寸宽 × 2.5英寸高）
fig, ax = plt.subplots(figsize=(3.5, 2.5))

# 数据
batch_sizes = df["Batch Size"]
models = df.columns[1:]

# 样式
markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', 'H']
linestyles = ['-', '--', '-.', ':']
colors = plt.cm.tab10.colors

# 绘图（细线 + 小标记）
for i, model in enumerate(models):
    if model == "LiteEdgeNet.pt":
            ax.plot(batch_sizes, df[model],
                label=model.replace(".pt", ""),
                marker='*',
                linestyle=linestyles[i % len(linestyles)],
                color=colors[i % len(colors)],
                linewidth=1.5,
                markersize=6,
                zorder=3)
    else:
        ax.plot(batch_sizes, df[model],
                label=model.replace(".pt", ""),
                marker=markers[i % len(markers)],
                linestyle=linestyles[i % len(linestyles)],
                color=colors[i % len(colors)],
                linewidth=0.6,
                markersize=2)

# 设置坐标轴和网格
ax.set_xlabel("Batch Size")
ax.set_ylabel("FPS")
ax.set_xticks(batch_sizes)
ax.grid(True, linestyle='--', linewidth=0.6, color='gray')

# 显示边框
for spine in ax.spines.values():
    spine.set_visible(True)

# 图例放在图外顶部，圆角灰色边框
legend = ax.legend(loc='lower center',
                   bbox_to_anchor=(0.5, 1.05),
                   ncol=3,
                   fontsize=6,
                   frameon=True)
legend.get_frame().set_linewidth(0.8)
legend.get_frame().set_edgecolor('gray')
legend.get_frame().set_facecolor('white')
legend.get_frame().set_boxstyle('round,pad=0.3')

# 布局调整：给图例留空间
plt.tight_layout(rect=[0, 0, 1, 0.95])

# 保存图像
plt.savefig("inference_fps_plot_thin1.pdf", dpi=300, bbox_inches='tight')
plt.savefig("inference_fps_plot_thin1.png", dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
