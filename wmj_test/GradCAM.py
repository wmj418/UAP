import torch
import torchvision.models as models
from torchvision.transforms import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

# -----------------------------
# 1. 读图 & 模型初始化
# -----------------------------
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
torch.hub.set_dir(download_path)
# img_path = "/mnt/experiment_data/tanzhi/PSP_UAP/data/ImageNet1K/images/c6166621198a3de4.png"
img_path = "/mnt/experiment_data/tanzhi/PSP_UAP/data/ImageNet1K/images/000b7d55b6184b08.png"

uap_path = "/mnt/experiment_data/tanzhi/UAP_DATA/TRMUAP/TRMUAP_ORI/Final_UAP/TRM_UAP_ORI_vgg19_dataset=imagenet_p_rate=0.8_n_rate=0.8_seed=123_lambda=0.5_prior=jigsaw.npy"


img = np.array(Image.open(img_path).convert("RGB").resize((224,224))) / 255.0

# 使用 VGG19
model = models.vgg19(pretrained=True)
model.eval()

# 使用 VGG19 的最后一层卷积层（conv5_4）
target_layers = [model.features[34]]

cam = GradCAM(model=model, target_layers=target_layers)

# -----------------------------
# 2. 标签映射
# -----------------------------
import json, urllib.request
imagenet_classes = json.load(urllib.request.urlopen(
    "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
))

def idx2label(idx):
    return imagenet_classes[str(idx)][1]

def predict_label(img_tensor):
    with torch.no_grad():
        out = model(img_tensor)
        prob = torch.softmax(out, 1)
        conf, pred = torch.max(prob, 1)
    return pred.item(), conf.item()

def preprocess(img_np):
    return preprocess_image(img_np, mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]).float()

# -----------------------------
# 3. 构建 UAP & Adv
# -----------------------------
delta = torch.tensor(np.load(uap_path)).float().squeeze().permute(1,2,0).numpy()

# UAP 可视化（归一化便于展示）
delta_vis = (delta - delta.min()) / (delta.max() - delta.min() + 1e-8)

adv = np.clip(img + delta, 0, 1)

# -----------------------------
# 4. CAM 可视化
# -----------------------------
# Clean CAM
img_tensor = preprocess(img)
cam_map_clean = cam(input_tensor=img_tensor)[0]
vis_clean = show_cam_on_image(img, cam_map_clean, use_rgb=True)
lbl_c, cf_c = predict_label(img_tensor)

# Adv CAM
adv_tensor = preprocess(adv)
cam_map_adv = cam(input_tensor=adv_tensor)[0]
vis_adv = show_cam_on_image(adv, cam_map_adv, use_rgb=True)
lbl_a, cf_a = predict_label(adv_tensor)

# -----------------------------
# 5. 五列可视化
# -----------------------------
fig, axs = plt.subplots(1, 5, figsize=(24,6))

# 1 原图
axs[0].imshow(img)
axs[0].set_title("Original")
axs[0].axis("off")

# 2 Clean CAM
axs[1].imshow(vis_clean)
axs[1].set_title(f"Clean CAM\n{idx2label(lbl_c)} ({cf_c*100:.1f}%)")
axs[1].axis("off")

# 3 UAP(delta)
axs[2].imshow(delta_vis)
axs[2].set_title("UAP (δ)")
axs[2].axis("off")

# 4 对抗图像
axs[3].imshow(adv)
axs[3].set_title("Adversarial Image")
axs[3].axis("off")

# 5 Adv CAM
axs[4].imshow(vis_adv)
axs[4].set_title(f"Adv CAM\n{idx2label(lbl_a)} ({cf_a*100:.1f}%)")
axs[4].axis("off")

plt.tight_layout()
plt.show()
