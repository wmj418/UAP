import os

import numpy as np
import skimage.io as sio
import json
import cv2
import random
import math
import torch.utils
import torchvision
from matplotlib import pyplot as plt
#import tensorflow as tf
from skimage.transform import resize
#from scipy.misc import imread, imresize
from imageio import imread
import torch
from torchvision.models import resnet18,vgg19,vgg16,resnet34,resnet152,googlenet,alexnet

import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import datasets

# TORCH_HUB_DIR = '/home/ubuntu/tanzhi/TRMUAP-main/TorchHub'
TORCH_HUB_DIR = r'/mnt/experiment_data/tanzhi/TRMUAP-main/TorchHub'


IMAGENET_VAL_DIR = r'/mnt/experiment_data/tanzhi/PSP_UAP/data/Imagenet/val'


def normalize(x):
    """
    Normalizes a batch of images with size (batch_size, 3, height, width)
    by mean and std dev expected by PyTorch models
    """
    mean = torch.Tensor([0.485, 0.456, 0.406])
    std = torch.Tensor([0.229, 0.224, 0.225])
    return (x - mean.type_as(x)[None,:,None,None]) / std.type_as(x)[None,:,None,None]


def validate_arguments(test_model):
    models = ['vgg16', 'vgg19', 'resnet50', 'resnet152', 'alexnet', 'densenet121', 'mobilenet_v3_large', 'inception_v3',
              'vgg16', 'googlenet', 'convnext_large', 'efficientnet_b0', 'efficientnet_b2',
              'regnet_y_8gf', ]

    if not (test_model in models):
        print ('Argument Error: invalid network')
        exit(-1)


def get_uap(path,device):
    uap = np.load(path)
    uap = torch.tensor(uap, device=device)
    return uap


def plot(uap):
    """ 可视化 Universal Adversarial Perturbation """
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()  # 转换为 NumPy
    if uap.shape == (1, 3, 224, 224):
        uap = uap.squeeze(0)  # 变成 (3, 224, 224)

    uap = np.transpose(uap, (1, 2, 0))  # 变成 (224, 224, 3) 以便 Matplotlib 处理
    uap = (uap - uap.min()) / (uap.max() - uap.min())  # 归一化到 [0,1]

    plt.imshow(uap)
    plt.axis("off")
    plt.title("Universal Adversarial Perturbation (UAP)")
    plt.show()


def save(uap, output_dir='/home/ubuntu/tanzhi/TRMUAP-main/dataset/uap', filename='uap.png'):
    """
    动态保存 Universal Adversarial Perturbation 图片

    参数:
    uap: Universal Adversarial Perturbation 数据
    output_dir: 输出目录，默认为 '/home/ubuntu/tanzhi/TRMUAP-main/dataset/uap'
    filename: 文件名，默认为 'uap.png'
    """
    if isinstance(uap, torch.Tensor):
        uap = uap.detach().cpu().numpy()  # 转换为 NumPy

    if uap.shape == (1, 3, 224, 224):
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
def prepare_for_model(args,model_name,device,initialize=True):
    '''
    Return a pretrained model on device.
    '''
    if initialize == True:
        if args.val_dataset_name == 'imagenet':
            args.all_model = [
                torchvision.models.alexnet(pretrained=True),
                torchvision.models.vgg16(pretrained=True),
                torchvision.models.vgg19(pretrained=True),
                torchvision.models.resnet50(pretrained=True),
                torchvision.models.resnet152(pretrained=True),
                torchvision.models.googlenet(pretrained=True),
                # torchvision.models.densenet121(pretrained=True),
                # torchvision.models.mobilenet_v3_large(pretrained=True),
                # torchvision.models.inception_v3(pretrained=True, aux_logits=False),
                # torchvision.models.convnext_large(pretrained=True),
                # torchvision.models.efficientnet_b0(pretrained=True),
                # torchvision.models.efficientnet_b2(pretrained=True),
                # torchvision.models.regnet_y_8gf(pretrained=True),
            ]

            args.all_model_name = [
                'alexnet',
                  'vgg16',
                'vgg19',
                'resnet50',
                'resnet152',
                'googlenet',
                # 'densenet121',
                # 'mobilenet_v3_large',
                # 'inception_v3',
                # 'convnext_large',
                # 'efficientnet_b0',
                # 'efficientnet_b2',
                # 'regnet_y_8gf',
            ]
            args.delta_size = 224
        # else:
        #     cifar_path = 'TorchHub/checkpoints/cifar10/'
        #     args.all_path = []
        #     args.all_model_name = ['vgg16', 'vgg19', 'resnet18', 'resnet34', 'resnet152', 'googlenet']
        #     for i in range(len(args.all_model_name)):
        #         args.all_path.append(cifar_path + args.all_model_name[i] + '.pth')
        #     args.all_model = [cifar10_models.VGG('VGG16'), cifar10_models.VGG('VGG19'),
        #                       cifar10_models.ResNet18(), cifar10_models.ResNet34(),
        #                       cifar10_models.ResNet152(), cifar10_models.GoogLeNet()]
        #     args.delta_size = 32
    model_index = args.all_model_name.index(model_name)
    if args.val_dataset_name == 'imagenet':
        model = args.all_model[model_index].to(device)
    # else:
    #     model = load_model_cifar10(args.all_model[model_index], args.all_path[model_index], device)
    return model


# 定义各模型对应的输入尺寸
MODEL_INPUT_SIZE = {
    'alexnet': 224,
    'vgg16': 224,
    'vgg19': 224,
    'resnet50': 224,
    'resnet152': 224,
    'googlenet': 224,
    'densenet121': 224,
    'mobilenet_v3_large': 224,
    'inception_v3': 299,  # 特殊
    'convnext_large': 224,
    'efficientnet_b0': 224,
    'efficientnet_b2': 260,
    'regnet_y_8gf': 224,
}

def get_data_loader(dataset_name, seed, batch_size=64, shuffle=False, analyze=False, model_name='resnet50'):
    """
    Returns DataLoaders with validation/test images for dataset_name.
    Dynamically resizes input according to the model_name.
    """
    # 设置随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # 根据模型选择输入尺寸
    input_size = MODEL_INPUT_SIZE.get(model_name, 224)

    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
    ])

    cifar_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
    ])

    if dataset_name.lower() == 'imagenet':
        val_dataset = datasets.ImageFolder(
            IMAGENET_VAL_DIR,
            transform=transform
        )

        if analyze:
            dataset = DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
            return dataset

        # 随机抽取 50000 张图片作为子集
        total_images = len(val_dataset)
        subset_size = 50000
        assert subset_size <= total_images, "Subset size is larger than the dataset!"
        subset_indices = random.sample(range(total_images), subset_size)
        subset_dataset = torch.utils.data.Subset(val_dataset, subset_indices)

        # 拆分训练/测试集
        N = int(subset_size * 0.02)
        split_sizes = [N, subset_size - N]
        split_sizes_test = [N, split_sizes[1] - N]

        train_dataset, test_dataset = torch.utils.data.random_split(subset_dataset, split_sizes)
        test_dataset, _ = torch.utils.data.random_split(test_dataset, split_sizes_test)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)

        return train_loader, test_loader

    else:
        return None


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
        h_pad = int(rows*abs(math.cos(rot/180.0*math.pi)) +
                    cols*abs(math.sin(rot/180.0*math.pi)))
        w_pad = int(cols*abs(math.cos(rot/180.0*math.pi)) +
                    rows*abs(math.sin(rot/180.0*math.pi)))
        final_img = np.zeros((h_pad, w_pad, 3))
        final_img[(h_pad-rows)//2:(h_pad+rows)//2, (w_pad-cols) //
                  2:(w_pad+cols)//2, :] = np.copy(img_temp)
        M = cv2.getRotationMatrix2D((w_pad//2, h_pad//2), rot, 1)
        final_img = cv2.warpAffine(
            final_img, M, (w_pad, h_pad), flags=cv2.INTER_NEAREST)
        part_denom = (math.cos(2*rot/180.0*math.pi))
        w_inside = int((cols*abs(math.cos(rot/180.0*math.pi)) -
                        rows*abs(math.sin(rot/180.0*math.pi)))/part_denom)
        h_inside = int((rows*abs(math.cos(rot/180.0*math.pi)) -
                        cols*abs(math.sin(rot/180.0*math.pi)))/part_denom)
        final_img = final_img[(h_pad-h_inside)//2:(h_pad+h_inside)//2,
                              (w_pad - w_inside)//2:(w_pad + w_inside)//2, :].astype('uint8')
        return final_img
    else:
        return img_temp


def rand_crop(img_temp, dim=224):
    h = img_temp.shape[0]
    w = img_temp.shape[1]
    trig_h = trig_w = False
    if(h > dim):
        h_p = int(random.uniform(0, 1)*(h-dim))
        img_temp = img_temp[h_p:h_p+dim, :, :]
    elif(h < dim):
        trig_h = True
    if(w > dim):
        w_p = int(random.uniform(0, 1)*(w-dim))
        img_temp = img_temp[:, w_p:w_p+dim, :]
    elif(w < dim):
        trig_w = True
    if(trig_h or trig_w):
        pad = np.zeros((dim, dim, 3), dtype='uint8')
        pad[:, :, 0] += 127
        pad[:, :, 1] += 127
        pad[:, :, 2] += 127
        pad[:img_temp.shape[0], :img_temp.shape[1], :] = img_temp
        return pad
    else:
        return img_temp


def randomizer(img_temp):
    dim = 224
    flip_p = random.uniform(0, 1)
    scale_p = random.uniform(0, 1)
    blur_p = random.uniform(0, 1)
    blur_val = random.choice([3, 5, 7, 9])
    rot_p = np.random.uniform(0, 1)
    rot = random.choice([-10, -7, -5, -3, 3, 5, 7, 10])
    if(scale_p > .5):
        scale = random.uniform(0.75, 1.5)
    else:
        scale = 1
    if(img_temp.shape[0] < img_temp.shape[1]):
        ratio = dim*scale/float(img_temp.shape[0])
    else:
        ratio = dim*scale/float(img_temp.shape[1])
    img_temp = cv2.resize(
        img_temp, (int(img_temp.shape[1]*ratio), int(img_temp.shape[0]*ratio)))
    img_temp = flip(img_temp, flip_p)
    img_temp = rotate(img_temp, rot, rot_p)
    img_temp = blur(img_temp, blur_p, blur_val)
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



