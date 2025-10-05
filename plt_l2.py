import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch.nn as nn
import os
import numpy as np

# 加载模型
model = YOLO("D:/论文/code/yolov8n.pt")

# 保存路径
save_dir = r"D:/论文/code/l2_cldp_l2hist"
os.makedirs(save_dir, exist_ok=True)

layer_idx = 0

for module in model.model.modules():
    if isinstance(module, nn.Conv2d):
        weight = module.weight.data  # [out_channels, in_channels, kH, kW]
        out_channels = weight.size(0)
        if out_channels < 2:
            layer_idx += 1
            continue

        # ==== 计算 L2 范数 ====
        l2_norms = torch.norm(weight.view(out_channels, -1), p=2, dim=1).cpu().numpy()

        # ==== CLDP 剪枝 ====
        # 1. 将每个卷积核展平为向量
        filters = weight.view(out_channels, -1)  # shape: [N, d]
        # 2. 计算质心（centroid）
        centroid = torch.mean(filters, dim=0)
        # 3. 计算每个 filter 到质心的平方欧氏距离
        distances = torch.sum((filters - centroid) ** 2, dim=1)
        # 4. 找到最靠近质心的 30% 滤波器（最冗余）
        num_pruned = int(0.3 * out_channels)
        if num_pruned == 0:
            layer_idx += 1
            continue
        sorted_dist, sorted_indices = torch.sort(distances)
        pruned_indices = sorted_indices[:num_pruned]

        # === 获取被剪掉的 L2 范数 ===
        pruned_l2_norms = l2_norms[pruned_indices.cpu().numpy()]

        # ==== 绘图 ====
        bins = 20
        all_counts, bin_edges = np.histogram(l2_norms, bins=bins)
        pruned_counts, _ = np.histogram(pruned_l2_norms, bins=bin_edges)
        x = (bin_edges[:-1] + bin_edges[1:]) / 2
        width = bin_edges[1] - bin_edges[0]

        plt.figure(figsize=(6, 4))
        # 蓝色柱状图：所有滤波器的 L2 分布
        plt.bar(x, all_counts, width=width, color='skyblue', edgecolor='black', label='All filters')
        # 橙色部分叠加在上方：被剪掉的滤波器（同一个 bin 中部分）
        plt.bar(x, pruned_counts, width=width, color='orange', edgecolor='black', label='Pruned filters')

        plt.xlabel("L2 norm")
        plt.ylabel("convolution kernels")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_path = os.path.join(save_dir, f"layer_{layer_idx}_cldp_l2.png")
        plt.savefig(save_path, dpi=600)
        plt.close()

        layer_idx += 1

print(f"✅ 已成功保存 {layer_idx} 张 CLDP 剪枝后 L2 范数分布图至: {save_dir}")
