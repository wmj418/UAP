import numpy as np
import torch
import torch.nn.functional as F
import cv2
import math
import skimage.io as sio
import random
import time
# import cupy as cp

from skimage.transform import resize
from imageio import imread
from skimage import filters
from skimage.morphology import disk
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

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


def randomizer(img_temp,size):
    dim = size 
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
    img_temp = rand_crop(img_temp,dim)
    return img_temp


def img_preprocess(im,img_path=None, size=224, augment=False):
    '''
    A generic preprocessor for the range prior
    '''
    mean = [127.5,127.5,127.5]
    if img_path == None:
        img = im
    else:
        img = imread(img_path)
    if augment:
        img = randomizer(img,size)
    if len(img.shape) == 2:
        img = np.dstack([img, img, img])
    if size <= 224:
        resFac = 256.0/min(img.shape[:2])   # 
    else:
        resFac = 330.0/min(img.shape[:2])

    newSize = list(map(int, (img.shape[0]*resFac, img.shape[1]*resFac)))
    img = resize(img, newSize, mode='constant', preserve_range=True)
    offset = [newSize[0]/2.0 - np.floor(size/2.0), newSize[1]/2.0-np.floor(size/2.0)]
    img = img[int(offset[0]):int(offset[0])+size,
              int(offset[1]):int(offset[1])+size, :]
    img[:, :, 0] -= mean[2]
    img[:, :, 1] -= mean[1]
    img[:, :, 2] -= mean[0]
    img[:, :, [0, 1, 2]] = img[:, :, [2, 1, 0]]
    img = np.reshape(img, [1, size, size, 3])
    return img


def get_ranlist(num,min=0,max=225):
    list = [min]
    try:
        for i in range(num):
            x = random.randrange(min,max,step=1)
            list.append(x)
        return sorted(list)
    except:
        raise


def shuffle(img,wide=5,high=7,min=0,max=256,bound=224):
    wide_list = get_ranlist(wide,max=bound+1)   # 图像在水平方向（宽）和垂直方向（高）上的分割块数
    high_list = get_ranlist(high,max=bound+1)   # 通过 get_ranlist 函数生成一系列随机的位置，用于在图像的宽度和高度方向进行切割。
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
            img[0, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)  # 每个区块随机上色
            img[1, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)
            img[2, w_start:w_end, h_start:h_end] = random.randrange(min,max,1)
    return img


def shuffle_gpu(img, wide=5, high=7, min=0, max=256, bound=224):
    """
    GPU加速版本的shuffle函数（向量化随机数生成）
    
    Args:
        img: 图像张量 [C, H, W]
        wide: 水平方向分割数量
        high: 垂直方向分割数量
        min: 随机颜色最小值
        max: 随机颜色最大值
        bound: 图像边界尺寸
    
    Returns:
        img: 填充后的图像张量
    """
    device = img.device
    
    # 生成随机分割位置（get_ranlist返回长度为num+1的列表）
    wide_list = get_ranlist(wide, min=0, max=bound+1)
    high_list = get_ranlist(high, min=0, max=bound+1)
    
    # 关键优化：在GPU上批量生成所有块的随机颜色
    # wide_list和high_list长度都是num+1，所以块数为(len-1) * (len-1)
    n_blocks = (len(wide_list) - 1) * (len(high_list) - 1)
    random_colors = torch.randint(min, max, (3, n_blocks), 
                                  device=device, dtype=img.dtype)
    
    # 填充每个块
    block_idx = 0
    for i in range(len(wide_list) - 1):
        w_start = wide_list[i]
        w_end = wide_list[i + 1]
        
        for j in range(len(high_list) - 1):
            h_start = high_list[j]
            h_end = high_list[j + 1]
            
            # 使用预生成的随机颜色（GPU操作）
            img[0, w_start:w_end, h_start:h_end] = random_colors[0, block_idx]
            img[1, w_start:w_end, h_start:h_end] = random_colors[1, block_idx]
            img[2, w_start:w_end, h_start:h_end] = random_colors[2, block_idx]
            block_idx += 1
    
    return img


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


def get_gauss_prior(args):
    '''
    The Gaussian noise is used
    as range-prior to simulate the real image.
    '''
    for i in range(args.prior_batch):
        im = None
        im = make_some_noise_gauss(args.std,args.delta_size)
        prior = img_preprocess(im = im,size=args.delta_size,augment=True)
        prior = np.moveaxis(prior, -1, 1)/255
        prior = torch.Tensor(prior)#.unsqueeze(0)
        if i == 0:
            prior_batch = prior
        else:
            prior_batch = torch.cat([prior_batch, prior], dim=0)

    return prior_batch


def curriculum_strategy_gauss(iter,args):
    if iter == 1600 or iter == 2400 or iter == 3200:
        args.prior_batch = args.prior_batch * 2
    if iter % args.gauss_t0 == 0 and args.std < 127:
        args.std = args.std + args.gauss_gamma
    if args.std > 127:
        args.std = 127
    return args


def get_jigsaw_old(img,args,min=0,max=256):
    img_shape = torch.zeros_like(img.detach()).squeeze(0)   # 获取输入图像的形状框架
    img_batch = torch.zeros_like(img.detach()).squeeze(0)

    filters_disk = disk(5) # 创建滤波矩阵
    for j in range(args.prior_batch):
        # googlenet used the set of args.fre+2 and args.fre for the jigsaw image
        if args.fre == "random":
            fre = random.randint(10,30)
        else:
            fre = args.fre
        try:
            if "googlenet" in args.surrogate_model:
                ximg = shuffle(img_shape,fre+2,fre,min,max)
            else:
                ximg = shuffle(img_shape,fre,fre,min,max)
        except:
            print(f"输入图像形状：{img_shape.shape}")
            raise

        if args.jigsaw_filter == True:  # 中值滤波
            ximg = ximg.cpu().numpy()
            for i in range(len(ximg)):
                ximg[i] = filters.median(ximg[i],filters_disk)
            ximg = torch.from_numpy(ximg).to(img.device)
        ximg = ximg.unsqueeze(0)  
        ximg = ximg / 255
        if j == 0:
            img_batch = ximg
        else:
            img_batch = torch.cat([img_batch, ximg], dim=0)
    return img_batch


from kornia.filters import median_blur
def get_jigsaw(img, args, min=0, max=256):
    """
    完全GPU加速版本的jigsaw生成函数（使用Kornia中值滤波）
    
    Args:
        img: 输入图像张量 [1, C, H, W]
        args: 参数对象，需包含 prior_batch, fre, surrogate_model, jigsaw_filter
        min: 随机颜色最小值
        max: 随机颜色最大值
    
    Returns:
        img_batch: 生成的jigsaw图像批次 [prior_batch, C, H, W]
    """
    device = img.device
    img_shape = torch.zeros_like(img.detach()).squeeze(0)  # [C, H, W]
    
    # 预分配整个batch的内存（关键优化：避免循环中的torch.cat）
    batch_size = args.prior_batch
    c, h, w = img_shape.shape
    img_batch = torch.zeros(batch_size, c, h, w, device=device)
    
    for j in range(batch_size):
        # 确定分割频率
        if args.fre == "random":
            fre = random.randint(10, 30)
        else:
            fre = args.fre
        
        # 生成jigsaw图像（在GPU上）
        try:
            if "googlenet" in args.surrogate_model:
                ximg = shuffle_gpu(img_shape.clone(), fre+2, fre, min, max, bound=h)
            else:
                ximg = shuffle_gpu(img_shape.clone(), fre, fre, min, max, bound=h)
        except:
            print(f"输入图像形状：{img_shape.shape}")
            raise
        
        # 中值滤波（完全在GPU上执行！）
        if args.jigsaw_filter:
            ximg = median_blur(ximg.unsqueeze(0), kernel_size=(5, 5)).squeeze(0)
        
        # 归一化并存入batch
        img_batch[j] = ximg / 255.0
    
    return img_batch


def curriculum_strategy_jigsaw(iter_num,args):
    if "resnet" in args.surrogate_model:
        if iter_num == 1600 or iter_num == 3200:
            args.prior_batch = args.prior_batch * 2
        if iter_num < 1000:
            if iter_num % 200 == 0:
                args.fre += 1
        if iter_num >= 1000:  # and iter_num < 4200:
            if iter_num % 400 == 0:
                args.fre += 1
    elif "googlenet" in args.surrogate_model:
        if iter_num == 1600 or iter_num == 2400 or iter_num == 3200:
            args.prior_batch = args.prior_batch * 2
        if iter_num <= 1200:
            if iter_num % 400 == 0:
                args.fre += 1
        if iter_num > 1200: # and iter_num <= 3000:
            if iter_num % 600 == 0:
                args.fre += 1
    else:    
        if iter_num == 1600 or iter_num == 3200:
            args.prior_batch = args.prior_batch*2
        if iter_num % args.jigsaw_t0 == 0 and iter_num < args.jigsaw_end_iter:
            args.fre = args.fre + args.jigsaw_gamma
            
    return args