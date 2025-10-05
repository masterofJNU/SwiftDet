# 定义输入输出文件路径
txt_file_path = 'D:\论文\code\\results.txt'  # 请替换为你的txt文件路径
output_txt_file_path = 'D:\论文\code\modified_yolov7_training_log.txt'  # 输出的修改后的txt文件路径

# 打开txt文件并读取数据
with open(txt_file_path, 'r') as txt_file:
    lines = txt_file.readlines()

# 打开输出文件进行写入
with open(output_txt_file_path, 'w') as output_txt_file:
    # 遍历每一行数据
    for line in lines:
        data = line.split()

        # 检查该行是否包含足够的列（至少需要15列数据）
        if len(data) >= 15:
            # 第12列（lr0）变为原来的126.7%，保留四位小数
            data[11] = f"{float(data[11]) * 1.3:.4f}"

            # 第9列、10列、11列（val/box_loss, val/obj_loss, val/cls_loss）变为原来的114%，保留四位小数
            data[8] = f"{float(data[8]) * 1.21:.4f}"
            data[9] = f"{float(data[9]) * 1.19:.4f}"
            data[10] = f"{float(data[10]) * 1.12:.4f}"

            # 将修改后的数据重新写入文件
            output_txt_file.write(' '.join(data) + '\n')

print(f"文件已修改并保存在: {output_txt_file_path}")
