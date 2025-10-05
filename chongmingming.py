import os

def rename_images(folder_path):
    # 第一步：先改成临时文件名
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    images.sort()
    
    # 先全部改成 temp_ 前缀
    for i, old_name in enumerate(images, start=1):
        ext = os.path.splitext(old_name)[1].lower()
        temp_name = f"temp_{i}{ext}"
        old_path = os.path.join(folder_path, old_name)
        temp_path = os.path.join(folder_path, temp_name)
        os.rename(old_path, temp_path)
    
    # 第二步：再改成目标文件名
    temp_images = [f for f in os.listdir(folder_path) if f.startswith("temp_")]
    temp_images.sort()
    
    for i, temp_name in enumerate(temp_images, start=1):
        ext = os.path.splitext(temp_name)[1].lower()
        new_name = f"{i}{ext}"
        temp_path = os.path.join(folder_path, temp_name)
        new_path = os.path.join(folder_path, new_name)
        os.rename(temp_path, new_path)
        print(f"重命名: {temp_name} -> {new_name}")

folder_path = r"D:\数据集"
rename_images(folder_path)