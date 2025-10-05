import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch.nn as nn
import os
import numpy as np

# 加载模型
model = YOLO("D:/论文/code/yolov8n.pt")

# 保存路径
save_dir = r"D:/论文/code/l2"
os.makedirs(save_dir, exist_ok=True)

layer_idx = 0

for module in model.model.modules():
    if isinstance(module, nn.Conv2d):
        weight = module.weight.data
        norms = torch.norm(weight.view(weight.size(0), -1), p=2, dim=1)  # 每个输出通道的 L2

        num_filters = norms.numel()
        num_pruned = int(num_filters * 0.3)

        if num_pruned == 0:
            print(f"跳过第 {layer_idx} 层（通道数过少）")
            layer_idx += 1
            continue

        # 得到被剪枝的索引（L2 最小的 30%）
        sorted_norms, indices = torch.sort(norms)
        pruned_indices = indices[:num_pruned]
        kept_indices = indices[num_pruned:]

        pruned_norms = norms[pruned_indices].cpu().numpy()
        kept_norms = norms[kept_indices].cpu().numpy()

        # 构造 bin
        bins = 20
        all_counts, bin_edges = np.histogram(norms.cpu().numpy(), bins=bins)
        pruned_counts, _ = np.histogram(pruned_norms, bins=bin_edges)

        x = (bin_edges[:-1] + bin_edges[1:]) / 2
        width = bin_edges[1] - bin_edges[0]

        # 可视化：先画蓝色（总），再画橙色（叠加在蓝色上方）
        plt.figure(figsize=(6, 4))
        plt.bar(x, all_counts, width=width, color='skyblue', edgecolor='black', label='Remaining')
        plt.bar(x, pruned_counts, width=width, color='orange', edgecolor='black', label='Pruned')

        plt.xlabel("L2 norm")
        plt.ylabel("Number of filters")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_path = os.path.join(save_dir, f"layer_{layer_idx}_l2_prune.png")
        plt.savefig(save_path, dpi=600)
        plt.close()

        layer_idx += 1

print(f"成功保存 {layer_idx} 张L2范数剪枝直方图至: {save_dir}")
