import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ------------------------------------------------------------
# 1. 读取通用对抗扰动 UAP
# ------------------------------------------------------------
uap_path = r"/mnt/experiment_data/tanzhi/PSP_UAP/results/midState/vgg16_gauss_checkpoint_delta_iter_200.npy"
PSP_delta = np.load(uap_path)
PSP_delta = torch.tensor(PSP_delta).float().squeeze()   # [3,224,224]

uap_path1 = r"/mnt/experiment_data/tanzhi/PSP_UAP/results/midState/vgg16_hybrid_checkpoint_delta_iter_200.npy"
HPSR_delta = np.load(uap_path1)
HPSR_delta = torch.tensor(HPSR_delta).float().squeeze()   # [3,224,224]

# ------------------------------------------------------------
# 2. 两个模型 VGG16 + ResNet152
# ------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

model1 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).to(device)
model2 = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1).to(device)

model1.eval()
model2.eval()

# ------------------------------------------------------------
# 3. ImageNet 预处理
# ------------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

# ------------------------------------------------------------
# 4. ImageNet 数据集
# ------------------------------------------------------------
imagenet_root = r"D:\Tool\JetBrains\PycharmProjects\advProject\PSP_UAP\data\Imagenet\val"
dataset = datasets.ImageFolder(imagenet_root, transform=transform)

# ------------------------------------------------------------
# 5. 定义预测函数
# ------------------------------------------------------------
def model_predict(model, img_tensor):
    x = normalize(img_tensor).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)

    label_id = logits.argmax(dim=1).item()
    conf = probs[0, label_id].item()
    return label_id, conf

# ------------------------------------------------------------
# 6. 寻找满足条件的图片 (VGG16 改标签, ResNet152 不变)
# ------------------------------------------------------------
found = False
max_try = 2000  # 最多尝试 2000 张

for _ in range(max_try):
    idx = np.random.randint(len(dataset))
    clean_img, _ = dataset[idx]

    adv_img = torch.clamp(clean_img + delta, 0, 1)

    # 两个模型 clean/adv 标签
    c_vgg, _ = model_predict(model1, clean_img)
    a_vgg, _ = model_predict(model1, adv_img)

    c_res, _ = model_predict(model2, clean_img)
    a_res, _ = model_predict(model2, adv_img)

    # 条件：VGG 改变，ResNet 不变
    if (c_vgg != a_vgg) and (c_res == a_res):
        found = True
        print(f"Found match at index {idx}")
        break

if not found:
    print("未找到满足条件的图片，请增大 max_try。")
    exit()

# ------------------------------------------------------------
# 7. 可视化函数
# ------------------------------------------------------------
def show(img_tensor, title):
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    plt.imshow(img_np)
    plt.title(title)
    plt.axis("off")

# ------------------------------------------------------------
# 8. 展示 VGG16 clean/adv 图像
# ------------------------------------------------------------
plt.figure(figsize=(15, 7))

clean_vgg_label, clean_vgg_conf = model_predict(model1, clean_img)
adv_vgg_label,  adv_vgg_conf  = model_predict(model1, adv_img)

clean_res_label, clean_res_conf = model_predict(model2, clean_img)
adv_res_label,  adv_res_conf  = model_predict(model2, adv_img)

# ---- clean 图 ----
plt.subplot(1, 2, 1)
show(clean_img,
     f"Clean Image\n"
     f"VGG16 → {clean_vgg_label} | {clean_vgg_conf:.4f}\n"
     f"ResNet152 → {clean_res_label} | {clean_res_conf:.4f}"
)

# ---- adv 图 ----
plt.subplot(1, 2, 2)
show(adv_img,
     f"Adversarial Image\n"
     f"VGG16 → {adv_vgg_label} | {adv_vgg_conf:.4f}\n"
     f"ResNet152 → {adv_res_label} | {adv_res_conf:.4f}"
)

plt.show()

# ResNet152 的 UAP
adv_img_resnet_uap = torch.clamp(clean_img + delta1, 0, 1)

# 在两个模型上预测
vgg_clean_label, vgg_clean_conf = model_predict(model1, clean_img)
vgg_adv_label,  vgg_adv_conf  = model_predict(model1, adv_img_resnet_uap)

res_clean_label, res_clean_conf = model_predict(model2, clean_img)
res_adv_label,  res_adv_conf  = model_predict(model2, adv_img_resnet_uap)

# 可视化
plt.figure(figsize=(12, 8))
# ---- clean 图 ----
plt.subplot(1, 2, 1)
show(clean_img,
     f"Clean Image\n"
     f"VGG16 → {vgg_clean_label} | {vgg_clean_conf:.4f}\n"
     f"ResNet152 → {res_clean_label} | {res_clean_conf:.4f}"
)

# ---- adv 图 ----
plt.subplot(1, 2, 2)
show(adv_img_resnet_uap,
     f"Adversarial Image\n"
     f"VGG16 → {vgg_adv_label} | {vgg_adv_conf:.4f}\n"
     f"ResNet152 → {res_adv_label} | {res_adv_conf:.4f}"
)

plt.show()
# ------------------------------------------------------------
# 10. UAP 可视化
# ------------------------------------------------------------
# 将 UAP 归一化到 [0,1]
def visualize_uap(uap_tensor, title):
    uap_vis = uap_tensor.clone()
    uap_vis = (uap_vis - uap_vis.min()) / (uap_vis.max() - uap_vis.min())
    uap_vis = uap_vis.permute(1, 2, 0).cpu().numpy()
    plt.imshow(uap_vis)
    plt.title(title)
    plt.axis("off")

plt.figure(figsize=(12, 6))

# ---- delta ----
plt.subplot(1, 2, 1)
visualize_uap(delta, "UAP (delta)")

# ---- delta1 ----
plt.subplot(1, 2, 2)
visualize_uap(delta1, "UAP (delta1)")

plt.show()
