import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt

# 读取图像
clean_img_path = "/mnt/experiment_data/tanzhi/PSP_UAP/data/Image/clean_image.png"
adv_img_path   = "/mnt/experiment_data/tanzhi/PSP_UAP/data/Image/adv_image.png"

clean_img = Image.open(clean_img_path).convert("RGB")  # 3通道
adv_img   = Image.open(adv_img_path).convert("RGB")

# 转为 Tensor，像素范围 [0,1]
to_tensor = T.ToTensor()
clean_img = to_tensor(clean_img)
adv_img   = to_tensor(adv_img)

# 1. 裁剪干净图像到 224x224
crop = T.CenterCrop(224)
clean_cropped = crop(clean_img)

# 2. 如果 adv_img 不是 224x224，也裁剪/缩放到 224x224
if adv_img.shape[1:] != (224, 224):
    adv_img = crop(adv_img)

# 3. 计算扰动
delta = adv_img - clean_cropped  # adv - clean

# 4. 可视化扰动
delta_vis = (delta - delta.min()) / (delta.max() - delta.min())
delta_vis = delta_vis.permute(1, 2, 0).cpu().numpy()

plt.figure(figsize=(5,5))
plt.imshow(delta_vis)
plt.axis('off')
plt.title("Visualized Perturbation")
plt.show()
