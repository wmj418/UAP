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

img_path = "/mnt/experiment_data/tanzhi/PSP_UAP/data/ImageNet1K/images/c6166621198a3de4.png"
img = np.array(Image.open(img_path).convert("RGB").resize((224,224))) / 255.0

model = models.vgg16(pretrained=True)
model.eval()

target_layers = [model.features[28]]
cam = GradCAM(model=model, target_layers=target_layers)

# -----------------------------
# 2. 标签映射
# -----------------------------
import json, urllib.request
url = "https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json"
imagenet_classes = json.load(urllib.request.urlopen(url))

def idx2label(idx):
    return imagenet_classes[str(idx)][1]

def predict_label(img_tensor):
    with torch.no_grad():
        out = model(img_tensor)
        prob = torch.softmax(out, 1)
        conf, pred = torch.max(prob, 1)
    return pred.item(), conf.item()

def preprocess(img_np):
    return preprocess_image(img_np, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).float()

# -----------------------------
# 3 行 × 10 列画布
# -----------------------------
fig, axs = plt.subplots(3, 10, figsize=(40, 12))
plt.subplots_adjust(wspace=0.05, hspace=0.15)
# ========= 第 1 行：TRMUAP iter 1~10 ===========
for i in range(1, 11):
    print(f"Processing TRMUAP iter {i}")

    trm_path = f"/mnt/experiment_data/tanzhi/PSP_UAP/results/midState/trm_vgg16_gauss_checkpoint_delta_iter_{i}.npy"
    delta = torch.tensor(np.load(trm_path)).float().squeeze().permute(1,2,0).numpy()

    adv = np.clip(img + delta, 0, 1)

    in_adv = preprocess(adv)
    cam_map = cam(input_tensor=in_adv)[0]
    vis = show_cam_on_image(adv, cam_map, use_rgb=True)

    label, conf = predict_label(in_adv)

    col = i - 1
    axs[0, col].imshow(vis)
    axs[0, col].set_title(f"TRMUAP {i}\n{idx2label(label)} ({conf*100:.1f}%)")
    axs[0, col].axis("off")

# ========= 第 2 行：PSP-UAP iter 1~10 ===========
for i in range(1, 11):
    print(f"Processing PSP iter {i}")

    psp_path = f"/mnt/experiment_data/tanzhi/PSP_UAP/results/midState/vgg16_gauss_checkpoint_delta_iter_{i}.npy"
    delta = torch.tensor(np.load(psp_path)).float().squeeze().permute(1,2,0).numpy()

    adv = np.clip(img + delta, 0, 1)

    in_adv = preprocess(adv)
    cam_map = cam(input_tensor=in_adv)[0]
    vis = show_cam_on_image(adv, cam_map, use_rgb=True)

    label, conf = predict_label(in_adv)

    col = i - 1
    axs[1, col].imshow(vis)
    axs[1, col].set_title(f"PSP {i}\n{idx2label(label)} ({conf*100:.1f}%)")
    axs[1, col].axis("off")

# ========= 第 3 行：HPSR-UAP iter 1~10 ===========
for i in range(1, 11):
    print(f"Processing HPSR iter {i}")

    hpsr_path = f"/mnt/experiment_data/tanzhi/PSP_UAP/results/midState/vgg16_hybrid_checkpoint_delta_iter_{i}.npy"
    delta = torch.tensor(np.load(hpsr_path)).float().squeeze().permute(1,2,0).numpy()

    adv = np.clip(img + delta, 0, 1)

    in_adv = preprocess(adv)
    cam_map = cam(input_tensor=in_adv)[0]
    vis = show_cam_on_image(adv, cam_map, use_rgb=True)

    label, conf = predict_label(in_adv)

    col = i - 1
    axs[2, col].imshow(vis)
    axs[2, col].set_title(f"HPSR {i}\n{idx2label(label)} ({conf*100:.1f}%)")
    axs[2, col].axis("off")

plt.tight_layout()
plt.show()
