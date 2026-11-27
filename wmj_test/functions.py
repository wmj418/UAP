import os

import numpy as np
import cv2
import random
import math
import timm
import torch.utils
from matplotlib import pyplot as plt
from skimage.transform import resize
from imageio import imread
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import datasets
import noise
import matplotlib.pyplot as plt
# TORCH_HUB_DIR = '/home/ubuntu/tanzhi/TRMUAP-main/TorchHub'
# data_path = '/home/ubuntu/tanzhi/TRMUAP-main/dataset/val'
# TORCH_HUB_DIR = '/root/autodl-tmp/PSP_UAP/TorchHub'
# TORCH_HUB_DIR = '/home/ubuntu/tanzhi/TRMUAP-main/TorchHub'
download_path = '/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'
# data_path = '/home/ubuntu/tanzhi/TRMUAP-main/dataset/val'
data_path = '/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val'

def normalize(x):
    """
    Normalizes a batch of images with size (batch_size, 3, height, width)
    by mean and std dev expected by PyTorch models
    """
    mean = torch.Tensor([0.485, 0.456, 0.406])
    std = torch.Tensor([0.229, 0.224, 0.225])
    return (x - mean.type_as(x)[None,:,None,None]) / std.type_as(x)[None,:,None,None]

def validate_arguments(test_model):
    # models = ['vgg16', 'vgg19', 'googlenet', 'alexnet', 'resnet152','resnet18','resnet34', 'inception_v3']
    models = ['vgg16', 'vgg19', 'resnet50', 'resnet152', 'alexnet', 'densenet121', 'mobilenet_v3_large', 'inception_v3', 'vgg16', 'googlenet', 'convnext_large','efficientnet_b0','efficientnet_b2','regnet_y_8gf',]
    if not (test_model in models):
        print ('Argument Error: invalid network')
        exit(-1)

def get_uap(path,device):
    uap = np.load(path)
    uap = torch.tensor(uap, device=device)
    return uap
def validate_vit_model(test_model):
    """
    Validate if the test_model is a supported ViT model (timm names).
    """
    vit_models = [
        'vit_base_patch16_224', 'vit_base_patch32_224',
        'vit_large_patch16_224', 'vit_large_patch32_224',
        'vit_small_patch16_224', 'vit_small_patch32_224',
        'cait_s24_224','convit_base'
    ]
    if test_model not in vit_models:
        print(f'Argument Error: invalid ViT network "{test_model}"')
        exit(-1)

def prepare_for_vit_timm(args, vit_model_name, device, initialize=True):
    """
    Load a ViT model via timm and put on device.
    """
    model = None
    if initialize:
        # 设置 delta_size 根据常用 ViT patch size
        args.delta_size = 224
        if "384" in vit_model_name:
            args.delta_size = 384
        try:
            model = timm.create_model(vit_model_name, pretrained=True)
            model = model.to(device)
        except Exception as e:
            raise ValueError(f"Error loading ViT model {vit_model_name}: {e}")
    return model
def prepare_for_model(args,model_name,device,initialize=True):
    '''
    Return a pretrained model on device.
    '''
    if initialize == True:
        if args.val_dataset_name == 'imagenet':
            model = eval("torchvision.models.{}(pretrained=True)".format(model_name)).to(device)
        args.delta_size = 224
        if 'inception' in model_name:
            args.delta_size = 299
        elif 'efficientnet_b2' in model_name:
            args.delta_size = 260
    if args.val_dataset_name == 'imagenet':
        model = eval("torchvision.models.{}(pretrained=True)".format(model_name)).to(device)
    return model
def get_data_loader(dataset_name, data_path, surrogate_model=None, batch_size=64, shuffle=False, analyze=False,
                    seed=126):
    """
    Returns a DataLoader with validation or test images for given dataset.

    Args:
        dataset_name (str): Name of the dataset, e.g., 'imagenet'
        data_path (str): Path to the dataset directory
        surrogate_model (str): Name of the model (used to choose input size)
        batch_size (int): Batch size for DataLoader
        shuffle (bool): Whether to shuffle the data
        analyze (bool): If True, return entire dataset for analysis
        seed (int): Random seed for reproducibility
    """
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Set image transform based on model type
    if surrogate_model and 'inception' in surrogate_model.lower():
        center_crop = 299
        transform = transforms.Compose([
            transforms.Resize(center_crop),
            transforms.CenterCrop(center_crop),
            transforms.ToTensor(),
        ])
    elif surrogate_model and 'efficientnet_b2' in surrogate_model.lower():
        center_crop = 260
        transform = transforms.Compose([
            transforms.Resize(center_crop),
            transforms.CenterCrop( center_crop),
            transforms.ToTensor(),
        ])
    else:
        center_crop = 224
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(center_crop),
            transforms.ToTensor(),
        ])

    if dataset_name.lower() == 'imagenet':
        val_dataset = datasets.ImageFolder(data_path, transform=transform)

        if analyze:
            return DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)

        # Split into train/test with fixed seed
        train_dataset, rest_dataset = torch.utils.data.random_split(val_dataset, [1000, len(val_dataset) - 1000],
                                                                    generator=torch.Generator().manual_seed(seed))
        test_dataset, _ = torch.utils.data.random_split(rest_dataset, [1000, len(rest_dataset) - 1000],
                                                        generator=torch.Generator().manual_seed(seed))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)

        return train_loader, test_loader
    else:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")


def flip(I, flip_p):
    if flip_p > 0.5:
        return I[:, ::-1, :]
    else:
        return I

def blur(img_temp, blur_p, blur_val):
    if blur_p > 0.5:
        return cv2.GaussianBlur(img_temp, (blur_val, blur_val), 1)
    else:
        return img_temp
def rotate(img_temp, rot, rot_p):
    if(rot_p > 0.5):
        rows, cols, ind = img_temp.shape
        # 计算旋转后图像的宽度和高度
        h_pad = int(rows*abs(math.cos(rot/180.0*math.pi)) + cols*abs(math.sin(rot/180.0*math.pi)))
        w_pad = int(cols*abs(math.cos(rot/180.0*math.pi)) + rows*abs(math.sin(rot/180.0*math.pi)))

        # 创建一个足够大的图像，能容纳旋转后的图像
        final_img = np.zeros((h_pad, w_pad, 3))

        # 将原始图像填充到新图像的中心
        final_img[(h_pad-rows)//2:(h_pad+rows)//2, (w_pad-cols)//2:(w_pad+cols)//2, :] = np.copy(img_temp)

        # 计算旋转矩阵
        M = cv2.getRotationMatrix2D((w_pad//2, h_pad//2), rot, 1)

        # 执行旋转操作
        final_img = cv2.warpAffine(final_img, M, (w_pad, h_pad), flags=cv2.INTER_NEAREST)

        # 计算旋转后的有效区域的大小
        part_denom = (math.cos(2*rot/180.0*math.pi))
        w_inside = int((cols*abs(math.cos(rot/180.0*math.pi)) -
                        rows*abs(math.sin(rot/180.0*math.pi)))/part_denom)
        h_inside = int((rows*abs(math.cos(rot/180.0*math.pi)) -
                        cols*abs(math.sin(rot/180.0*math.pi)))/part_denom)

        # 截取旋转后的有效区域，去除多余的空白部分
        final_img = final_img[(h_pad-h_inside)//2:(h_pad+h_inside)//2,
                              (w_pad - w_inside)//2:(w_pad + w_inside)//2, :].astype('uint8')

        return final_img
    else:
        return img_temp


def rand_crop(img_temp, dim=224):
    h = img_temp.shape[0]
    w = img_temp.shape[1]
    trig_h = trig_w = False

    # 如果高度大于目标尺寸，则进行随机裁剪
    if (h > dim):
        h_p = int(random.uniform(0, 1) * (h - dim))
        img_temp = img_temp[h_p:h_p + dim, :, :]
    elif (h < dim):
        trig_h = True

    # 如果宽度大于目标尺寸，则进行随机裁剪
    if (w > dim):
        w_p = int(random.uniform(0, 1) * (w - dim))
        img_temp = img_temp[:, w_p:w_p + dim, :]
    elif (w < dim):
        trig_w = True

    # 如果图像的高度或宽度小于目标尺寸，进行填充
    if (trig_h or trig_w):
        pad = np.zeros((dim, dim, 3), dtype='uint8')
        pad[:, :, 0] += 127
        pad[:, :, 1] += 127
        pad[:, :, 2] += 127

        # 将原图像填充到中间
        pad[:img_temp.shape[0], :img_temp.shape[1], :] = img_temp
        return pad
    else:
        return img_temp


def randomizer(img_temp):
    dim = 224  # 设置目标图像尺寸
    flip_p = random.uniform(0, 1)  # 随机生成翻转概率
    scale_p = random.uniform(0, 1)  # 随机生成缩放概率
    blur_p = random.uniform(0, 1)  # 随机生成模糊概率
    blur_val = random.choice([3, 5, 7, 9])  # 随机选择模糊的卷积核大小
    rot_p = np.random.uniform(0, 1)  # 随机生成旋转的概率
    rot = random.choice([-10, -7, -5, -3, 3, 5, 7, 10])  # 随机选择旋转角度
    # 根据概率决定是否进行缩放，且缩放范围是0.75到1.5之间
    if (scale_p > .5):
        scale = random.uniform(0.75, 1.5)
    else:
        scale = 1
    # 计算缩放后的比例
    if (img_temp.shape[0] < img_temp.shape[1]):
        ratio = dim * scale / float(img_temp.shape[0])
    else:
        ratio = dim * scale / float(img_temp.shape[1])
    # 缩放图像到新的尺寸
    img_temp = cv2.resize(
        img_temp, (int(img_temp.shape[1] * ratio), int(img_temp.shape[0] * ratio)))
    # 进行水平翻转
    img_temp = flip(img_temp, flip_p)
    # 进行旋转
    img_temp = rotate(img_temp, rot, rot_p)
    # 进行模糊处理
    img_temp = blur(img_temp, blur_p, blur_val)
    # 随机裁剪图像
    img_temp = rand_crop(img_temp)
    return img_temp


def img_preprocess(im,img_path=None, size=224, augment=False, model_name='1'):
    '''
    A generic preprocessor for the range prior
    '''
    mean = [127.5,127.5,127.5]
    #print(im.shape)
    if img_path == None:
        img = im
    else:
        img = imread(img_path)
    if augment:
        img = randomizer(img)
    if len(img.shape) == 2:
        # 转化为伪彩色图像
        img = np.dstack([img, img, img])
    if 'inception' in model_name:
        resFac = 299.0/min(img.shape[:2])
    elif 'efficientnet_b2' in model_name:
        resFac = 260.0 / min(img.shape[:2])
    else:
        resFac = 256.0/min(img.shape[:2])
    newSize = list(map(int, (img.shape[0]*resFac, img.shape[1]*resFac)))
    img = resize(img, newSize, mode='constant', preserve_range=True)
    offset = [newSize[0]/2.0 -
              np.floor(size/2.0), newSize[1]/2.0-np.floor(size/2.0)]
    #print(img.shape)
    img = img[int(offset[0]):int(offset[0])+size,
              int(offset[1]):int(offset[1])+size, :]
    #print(img.shape)
    img[:, :, 0] -= mean[2]
    img[:, :, 1] -= mean[1]
    img[:, :, 2] -= mean[0]
    img[:, :, [0, 1, 2]] = img[:, :, [2, 1, 0]]
    img = np.reshape(img, [1, size, size, 3])
    return img

def downsample(inp):
    return np.reshape(inp[1:-2, 1:-2, :], [1, 224, 224, 3])

def upsample(inp):
    out = np.zeros([227, 227, 3])
    out[1:-2, 1:-2, :] = inp
    out[0, 1:-2, :] = inp[0, :, :]
    out[-2, 1:-2, :] = inp[-1, :, :]
    out[-1, 1:-2, :] = inp[-1, :, :]
    out[:, 0, :] = out[:, 1, :]
    out[:, -2, :] = out[:, -3, :]
    out[:, -1, :] = out[:, -3, :]
    return np.reshape(out, [1, 227, 227, 3])

def make_some_noise_gauss(std,size):
    '''
    The range prior for input with gauss noise
    '''
    mean = [127.5,127.5,127.5]
    sd = [std,std+10,std+20]
    im = np.zeros((size, size, 3))

    for i in range(3):
        im[:, :, i] = np.random.normal(
            loc=mean[i], scale=sd[i], size=(size, size))

    im = np.clip(im, 0, 255)
    return im


def make_perlin_noise(height, width, scale=50, octaves=6, persistence=0.5, lacunarity=2.0):
    '''生成单张柏林噪声图像'''
    base_seed = random.randint(0, 10000)
    noise_img = np.zeros((height, width), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            noise_val = noise.pnoise2(i / scale, j / scale,
                                      octaves=octaves,
                                      persistence=persistence,
                                      lacunarity=lacunarity,
                                      repeatx=width,
                                      repeaty=height,
                                      base=base_seed)
            noise_img[i][j] = noise_val
    # 归一化到 0~255
    noise_img = (noise_img - noise_img.min()) / (noise_img.max() - noise_img.min())
    noise_img = (noise_img * 255).astype(np.uint8)
    return np.stack([noise_img] * 3, axis=-1)  # 转为3通道



def get_ranlist(num,min=0,max=225):
    list = [min]
    for i in range(num):
        x = random.randrange(min,max,step=1)
        list.append(x)
    return sorted(list)

def shuffle(img,wide=5,high=7,min=0,max=256,bound=224):
    #assert mode in [0, 1], 'check shuffle mode'

    wide_list = get_ranlist(wide,max=bound+1)
    high_list = get_ranlist(high,max=bound+1)
    for i in range(len(wide_list)):
        w_start = wide_list[i]
        if i < len(wide_list)-1:
            w_end = wide_list[i + 1]
        else:
            w_end = bound
        for j in range(len(high_list)):
            h_start = high_list[j]
            if j <len(high_list)-1:
                h_end = high_list[j+1]
            else:
                h_end = bound
            img[0, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)
            img[1, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)
            img[2, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)
    return img



def plot(uap):
    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    # -------- Tensor → NumPy --------
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()

    if uap.ndim == 4:   # (1, 3, H, W)
        uap = uap.squeeze(0)

    # (3, H, W) → (H, W, 3)
    uap = np.transpose(uap, (1, 2, 0))

    # 仅用于显示的归一化
    uap = (uap - uap.min()) / (uap.max() - uap.min() + 1e-8)

    # -------- 关键：去掉所有白边 --------
    plt.figure(figsize=(4, 4))
    plt.imshow(uap)
    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.show()


def save(uap, output_dir='/root/autodl-tmp/PSP_UAP/images/uap', filename='uap.png'):
    """
    动态保存 Universal Adversarial Perturbation 图片

    参数:
    uap: Universal Adversarial Perturbation 数据
    output_dir: 输出目录，默认为 '/home/ubuntu/tanzhi/PSP_UAP/images/uap'
    filename: 文件名，默认为 'uap.png'
    """
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()  # 转换为 NumPy

    if uap.shape == (1, 3, 224, 224):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    if uap.shape == (1, 3, 299, 299):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    if uap.shape == (1, 3, 260, 260):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)
    uap = np.transpose(uap, (1, 2, 0))  # 变成 (224, 224, 3) 以便 Matplotlib 处理
    uap = (uap - uap.min()) / (uap.max() - uap.min())  # 归一化到 [0,1]

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 构建完整的文件路径
    file_path = os.path.join(output_dir, filename)

    # 使用 imsave 保存图片
    plt.imsave(file_path, uap)

    print(f"UAP saved to {file_path}")
def plot_and_save_loss_curve(loss_list, save_path='loss_curve.png'):
    plt.figure(figsize=(8,5))
    plt.plot(loss_list, label='Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()  # 关闭图，避免内存泄漏


def visualize_training(history):
    """可视化训练过程指标"""
    plt.figure(figsize=(15, 10))

    # 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(history['iterations'], history['losses'], 'b-')
    plt.title('Training Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')

    # 饱和率曲线
    plt.subplot(2, 2, 4)
    plt.plot(history['iterations'], history['saturations'], 'r-')
    plt.title('Saturation Rate')
    plt.xlabel('Iteration')
    plt.ylabel('Saturation')

    plt.tight_layout()
    plt.savefig(r'/root/autodl-tmp/PSP_UAP/images/midstate/training_visualization.png')
    plt.show()
def plot_activation_diff_trends(activation_diff_history):


    # 假设每类都记录了相同轮数的值
    num_points = len(activation_diff_history["gauss"])
    iterations = list(range(num_points))

    plt.figure(figsize=(10, 6))
    plt.plot(iterations, activation_diff_history["gauss"], label="Gauss Activation Diff", color="blue")
    plt.plot(iterations, activation_diff_history["jigsaw"], label="Jigsaw Activation Diff", color="green")
    plt.plot(iterations, activation_diff_history["perlin"], label="Perlin Activation Diff", color="orange")

    plt.xlabel("Iteration")
    plt.ylabel("Activation Difference")
    plt.title("Activation Difference Trends During Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("activation_diff_trends.png")
    plt.close()
def plot_activation_diff_stacked_bar(activation_diff_history):
    # 假设数据长度一致
    num_points = len(activation_diff_history["gauss"])
    iterations = np.arange(num_points)

    # 取原始激活差
    gauss = np.array(activation_diff_history["gauss"])
    jigsaw = np.array(activation_diff_history["jigsaw"])
    perlin = np.array(activation_diff_history["perlin"])

    # 归一化成比例（每列和为1）
    total = gauss + jigsaw + perlin
    gauss_ratio = gauss / total
    jigsaw_ratio = jigsaw / total
    perlin_ratio = perlin / total

    plt.figure(figsize=(12, 6))

    # 底部先绘制 gauss
    plt.bar(iterations, gauss_ratio, label='Gauss', color='blue')

    # jigsaw 堆叠在 gauss 上面
    plt.bar(iterations, jigsaw_ratio, bottom=gauss_ratio, label='Jigsaw', color='green')

    # perlin 堆叠在 gauss + jigsaw 上面
    plt.bar(iterations, perlin_ratio, bottom=gauss_ratio + jigsaw_ratio, label='Perlin', color='orange')

    plt.xlabel('Iteration')
    plt.ylabel('Proportion')
    plt.title('Proportion of Activation Difference by Prior Type per Iteration')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig('activation_diff_stacked_bar.png')
    plt.show()


