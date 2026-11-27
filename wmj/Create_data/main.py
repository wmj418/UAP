import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import argparse
import torchvision
import os

import torchvision.transforms as transforms
import kornia.augmentation as K
import warnings
import time

from tqdm import tqdm
from loader import prepare_for_model
from utils import ensemble_model, Normalizer_Model, select_cuda_device

warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.")
warnings.filterwarnings("ignore", message="Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future.")

parser = argparse.ArgumentParser()
parser.add_argument('--surrogate_model', default="vit_base_patch16_224",
                    help='生成图片的源模型，例如 vgg19,alexnet,googlenet,resnet152,vit_base_patch16_224,deit_base_patch16_224')
parser.add_argument('--batch_size', type=int, default=1,help='生成的批大小')
parser.add_argument('--save_path', default="./artifitial_imgs", help='结果保存路径')

parser.add_argument('--base_img', default="normalize", help='初始化图片的方式')
parser.add_argument('--start_num_classes', type=int, default=0,help='生成图片类别范围起始')
parser.add_argument('--end_num_classes', type=int, default=1000,help='生成图片类别范围截止')
parser.add_argument('--create_img_num', type=int, default=10,help='每个类别生成图片的数量')
parser.add_argument('--size', type=int, default=224,help='生成图片的尺寸')
parser.add_argument('--min_iter', type=int, default=1,help='最小迭代次数')
parser.add_argument('--lr', default=10/255,help='UAP 的学习率')
parser.add_argument('--save_img', type=bool, default=True,help='是否保存图片')

parser.add_argument('--iter_num', type=int, default=1000,help='迭代优化的次数')
parser.add_argument('--retry_iter_num', type=int, default=2,help='生成图片出错时的重试次数')
parser.add_argument('--class_retry_num', type=int, default=2,help='每个类别的重试次数')
parser.add_argument('--loss', type=str, default="focus_logit(max)",help='生成使用的损失函数')
parser.add_argument('--flip_confid', default="random", help='生成图像的置信度阈值,random为随机阈值')

args = parser.parse_args()


class total_variation(nn.Module):
    def __init__(self,total_variation_weight=1):
        super(total_variation,self).__init__()
        self.total_variation_weight = total_variation_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h =  (x.size()[2]-1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.total_variation_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

def augment_cpu(raw_noise_image):
    # 生成增强参数
    size = raw_noise_image.shape[-1]
    rand_scale_value = np.random.choice([1, 0.975, 1.025, 0.95, 1.05], size = 1).item()   # 随机缩放。
    jitter_16 = ((torch.rand(1, 3, 1, 1)*16/255)).expand(1, 3, (size + 2*16), (size + 2*16)).to(device)  # 生成一个用于图像的随机抖动[-16,16]/255。
    scale_f = rand_scale_value   # 随机缩放的尺寸
    paded_size_16 = size + 2 * 16    #计算在两边填充 16 个单位后的新尺寸

    scaled_size = torch.tensor(int(paded_size_16 * scale_f), dtype=torch.int32) # 计算缩放后的尺寸
    scale_tensor = scaled_size.repeat(2).tolist()    # 将缩放尺寸复制成两份,作为图像尺寸的长与宽
    padding_16 = [16, 16, 16, 16]   # 创建一个填充张量，表示在图像的四周进行填充，上下不填充，左右各填充 16 个单位。
    jitter_8 = (((torch.rand(1, 3, 1, 1))*8/255)).expand(1, 3, scaled_size, scaled_size).to(device)   #生成一个用于缩放后图像的随机抖动[-8,8]。
    aug_noise = (torch.rand(1, 3, size, size).to(device)) * 10/255  # 生成随机增强噪音，介于（-10，10）
    
    # 实施数据增强
    noise_image = raw_noise_image.clip(0,1)
    noise_image_noised = noise_image + aug_noise  # 添加噪声
    noise_image_pad = F.pad(noise_image_noised, padding_16, 'reflect')  # 使用反射模式对图像进行填充
    noise_image_jitter_16 = noise_image_pad + jitter_16 # 添加更多的抖动
    noise_image_scaled = F.interpolate(noise_image_jitter_16, size=scale_tensor, mode='nearest')    # 对图像进行缩放
    noise_image_rotate = transforms.RandomRotation(degrees=5)(noise_image_scaled)  # 角度随机旋转3度
    noise_image_jitter_8 = noise_image_rotate + jitter_8    # 添加抖动
    noise_image_cropped = transforms.RandomCrop(size)(noise_image_jitter_8) # 裁剪出所需尺寸
    noise_image_final = noise_image_cropped

    return noise_image_final

def augment(raw_noise_image):
    """
    对输入图像进行随机增强（GPU 版本）
    输入:  (B, C, H, W)
    输出:  (B, C, H, W)
    """
    
    B, C, H, W = raw_noise_image.shape
    assert H == W, "当前实现默认输入为方形图像"

    size = H
    pad = 16
    device = raw_noise_image.device
    dtype = raw_noise_image.dtype

    # 从候选列表中随机选择一个缩放因子
    scale_choices = torch.tensor([1.0, 0.975, 1.025, 0.95, 1.05], device=device, dtype=dtype)
    rand_idx = torch.randint(0, scale_choices.numel(), (1,), device=device)
    scale_f = float(scale_choices[rand_idx].item())

    # 计算填充后的尺寸与缩放后的尺寸
    padded_size = size + 2 * pad
    scaled_size = int(round(padded_size * scale_f))

    # 生成随机抖动，范围为 [-16/255, 16/255]
    jitter_16 = (torch.rand(B, C, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * (16.0 / 255.0)

    # 生成随机抖动，范围为 [-8/255, 8/255]
    jitter_8 = (torch.rand(B, C, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * (8.0 / 255.0)

    # 生成随机增强噪声，范围为 [-10/255, 10/255]
    aug_noise = (torch.rand(B, C, size, size, device=device, dtype=dtype) * 2.0 - 1.0) * (10.0 / 255.0)

    # 构建随机旋转器
    rot = K.RandomRotation(
        degrees=5.0,
        p=1.0,
        same_on_batch=False,
        keepdim=True
    ).to(device)

    # 实施数据增强
    noise_image = raw_noise_image.clamp(0, 1)  # 将像素值限制在 [0,1]
    noise_image_noised = noise_image + aug_noise  # 添加随机噪声
    noise_image_pad = F.pad(noise_image_noised, (pad, pad, pad, pad), mode='reflect')  # 四周各填充 16
    noise_image_jitter_16 = noise_image_pad + jitter_16  # 添加 [-16/255, 16/255] 抖动
    noise_image_scaled = F.interpolate(noise_image_jitter_16, size=(scaled_size, scaled_size), mode='nearest')  # 随机缩放
    noise_image_rotate = rot(noise_image_scaled)  # 随机旋转，角度范围 [-5°, 5°]
    noise_image_jitter_8 = noise_image_rotate + jitter_8  # 添加 [-8/255, 8/255] 抖动

    # 随机裁剪回原始尺寸
    top = torch.randint(0, scaled_size - size + 1, (1,), device=device).item()
    left = torch.randint(0, scaled_size - size + 1, (1,), device=device).item()
    noise_image_cropped = noise_image_jitter_8[:, :, top:top + size, left:left + size]

    noise_image_final = noise_image_cropped
    return noise_image_final

def train_img(args,model,initial_noise_image_train,cls_no,save_img_path):   # 根据开源代码中复刻的数据增强步骤
    model.eval()
    batch_size = args.batch_size
    iters = tqdm(range(args.iter_num))   # 迭代次数

    succeed = 0 # 初始化优化成功标志

    noise_l_train = torch.full((batch_size,), int(cls_no.item()), dtype=torch.int32)  # 根据目标类别生成标签(batch_size)
    noise_image_init = initial_noise_image_train.clone().detach() #   noise_image_init操作
    optimizer = optim.Adam([noise_image_init], lr=args.lr) # 设置优化器以优化图片
    
    for j in iters:
        noise_image = noise_image_init # 反向传播使用
        noise_image.requires_grad = True
    
        # 随机参数
        if args.flip_confid == "random":
            flip_confid = torch.FloatTensor(1).uniform_(0.9, 0.99).item()  # 定义一个随机的置信度
        else:
            flip_confid = torch.FloatTensor(1).uniform_(float(args.flip_confid), 0.99).item()  # 基于设置下限定义一个随机的置信度
        
        # 进入计算图
        target = noise_l_train[0]   # 生成图像的目标标签

        # 数据增强
        aug_noise_image = augment(noise_image)

        # 进行优化
        net = model
        net_aug_logits = net(aug_noise_image)
        target_aug_logits = net_aug_logits[0][target]   # 获取目标类别的logit
        
        if args.loss == "tv":
            tv_loss = torch.mean(total_variation()(noise_image))
            loss = - target_aug_logits + 1e-3 * tv_loss
        elif args.loss == "focus_logit(max)":   # 最大化目标logit, 降低最大非目标logit
            non_target_logits = net_aug_logits.clone()
            non_target_logits[torch.arange(non_target_logits.shape[0]), target] = float('-inf')  # 避免影响最大值计算
            max_non_target_logits = non_target_logits.max(dim=1)[0]  # 取最大非目标 logit
            loss = max_non_target_logits - target_aug_logits
        elif args.loss == "focus_logit":    # 最大化目标logit, 降低所有非目标logit
            non_target_logits = net_aug_logits[0].clone()
            non_target_logits[target] = 0  # 将目标类别的logit置为0，计算非目标类别的logit总和
            sum_non_target_logits = non_target_logits.sum()
            loss = sum_non_target_logits - target_aug_logits
        else:    
            loss = - target_aug_logits
            
        optimizer.zero_grad()
        loss.backward() 
        optimizer.step()

        with torch.no_grad():
            noise_image.clamp_(0, 1)

        # 测试图像的结果
        # noise_image_pil = torchvision.transforms.ToPILImage()((noise_image_init * 255).byte().squeeze(0)) # 模拟被打开的文件 
        # noise_image_pil = torchvision.transforms.ToTensor()(noise_image_pil).unsqueeze(0).to(device)
        test_logits = net(noise_image)  
        test_softmax = F.softmax(test_logits, dim=1)
        test_pred = torch.argmax(test_softmax, dim=1)
        test_evid = test_logits[0, cls_no.item()]
        test_confid = test_softmax[0, cls_no.item()]
        
        iters.set_description(f"类别:{cls_no.item()} 迭代次数: {j} 分类结果:{int(test_pred)} 目标类别置信度: {test_confid.item():.2f} 目标类别logit:{test_evid.item():.2f}") 

        # 检测是否达成条件,至少迭代10次
        if (torch.mean(test_confid) > flip_confid or j >= 1499) and (j > args.min_iter):   
            if j == 1499:
                succeed = 0
                print(f"    生成失败！")
            else:
                succeed = 1
                print(f'    提前优化完成！置信度阈值为{flip_confid:.2f} 目标类别置信度为: {test_confid.item():.2f}')
            break
    
    # 保存图像
    if succeed: 
        os.makedirs(save_img_path,exist_ok=True)  #创建保存路径
        file_name = os.path.join(save_img_path,f"{test_evid:.4f}_{flip_confid:.2f}")
        temp = (noise_image_init * 255).byte().squeeze(0)
        image_pil = torchvision.transforms.ToPILImage()(temp)
        while os.path.exists(f"{file_name}.png"):
            print(f"{file_name}.png 已存在！")
            file_name = f"{file_name}_1"
        image_pil.save(f"{file_name}.png", format="PNG")
        print(f"已保存{file_name}.png！\n")

        return succeed,flip_confid
    else:   # 生成失败则返回当前分类结果和目标类别的置信度，不保存
        truth_type = int(test_pred)
        truth_confidence = test_softmax[0,truth_type] 
        save_error_img_path = os.path.join(os.path.dirname(save_img_path),"error",f"{cls_no.item()}_{str(truth_type)}")
        file_name = os.path.join(save_error_img_path,f"{'target'}_{test_confid:.4f}_{'truth'}_{truth_confidence}")
        return succeed,flip_confid

    
def create_model_img(args,model,device):  # 根据输出生成图片的过程
    start_classes = args.start_num_classes  # 从什么类别开始生成
    end_classes = args.end_num_classes  # 生成到什么类别为止
    save_path = os.path.join(args.save_path, args.loss)  # 保存路径
    create_img_num = args.create_img_num    # 每个类别的生成数量
    size = args.size    # 图片尺寸
    save_img = args.save_img

    for target in range(start_classes,end_classes):    # 逐类别生成
        img_count = 0   # 已生成的图片数量
        if save_img:   #定义保存路径
            model_name = args.surrogate_model    #按照使用模型创建保存路径
            save_img_path = os.path.join(save_path,f"{model_name}",f"{str(target)}")

        if os.path.exists(save_img_path):   #如果该路径已存在
            img_count = 0
            for root, dirs, files in os.walk(save_img_path): #检测已经生成的图片数量,已经生成过则跳过
                for file in files:
                    # 检查文件扩展名是否是图片格式
                    if os.path.splitext(file)[1].lower() == ".png":
                        img_count += 1
            if img_count >= args.create_img_num:
                print(f"{args.surrogate_model}类别{str(target)}的图像已生成完毕！")
                continue
            else:
                print(f"{args.surrogate_model}类别{str(target)}的图像已生成{img_count}张，待生成{create_img_num-img_count}张")
        else:
            print(f"正在生成{args.surrogate_model}类别{str(target)}的图像")

        fali_num = 0    # 当前类别失败次数
        for img_num in range(create_img_num-img_count):   # 逐个类别生成多张图片
            if fali_num > args.class_retry_num:
                break   # 失败次数过多则终止当前类别生成      
            succeed = 0 # 初始化图片生成成功标志
            retry_num = 0   # 重试次数
            while not succeed and retry_num < args.retry_iter_num:  # 开始生成
                if retry_num > 0:
                    print(f"尝试第{retry_num+1}次生成类别{str(target)}的图像")
                cls_no = torch.tensor([target]).to(device)   # 将目标标签转换为张量

                if args.base_img == "normalize":   # 生成0-1的正态分布图像
                    initial_noise_image = torch.randn(1,3,size,size).to(device)  

                elif args.base_img == "unnormalize":   # 逆归一化
                    imagenet_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # RGB 通道均值
                    imagenet_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # RGB 通道标准差
                    random_noise = torch.randn(1,3,size,size)  # 随机正态分布噪声
                    initial_noise_image = random_noise * imagenet_std + imagenet_mean
                    initial_noise_image  = torch.clamp(initial_noise_image, 0, 1).to(device)   # 限制像素值在 [0, 1] 范围

                else:
                    assert 0,"未知的生成参数！"

                succeed,flip_confid = train_img(args,model,initial_noise_image,cls_no,save_img_path)
                if succeed:
                    print(f"第{img_num+1}张生成成功,置信度要求为{flip_confid}")
                    break
                else:
                    print(f"第{img_num+1}张生成失败,置信度要求为{flip_confid}")
                    print(f"当前类别失败次数为{fali_num}")
                    retry_num +=1
            if retry_num >= args.retry_iter_num:    # 生成失败
                fali_num += 1
    return 0

if __name__ == '__main__':
    start_time = time.time()
    if "inception" in args.surrogate_model:
        args.size = 299
    else:
        args.size = 224
    available_device = select_cuda_device(1000)
    device = (available_device if available_device else "cpu")
    
    # 输出参数
    print(f"运行设置如下：")
    print(f"    保存路径为:{args.save_path}")
    print(f"    使用的模型为：{args.surrogate_model}")
    print(f"    使用的损失函数为：{args.loss}")
    print(f"    生成图片类别范围：{args.start_num_classes}-{args.end_num_classes}")
    print(f"    每个类别生成图片数量：{args.create_img_num}")
    print(f"    图像置信度阈值下限：{args.flip_confid}")
    models_set = []
    for model_name in args.surrogate_model.split(","):
        model = prepare_for_model(args,model_name,device)
        model = Normalizer_Model(model).to(device)   # 模型添加归一化层并移动到设备
        models_set.append(model)
        print(f"loading model:{model_name}")
    if len(models_set) > 1: # 多个模型则进行集成
        model = ensemble_model(models_set)
    else:
        model = models_set[0]
    create_model_img(args,model,device)
    end_time = time.time()
    elapsed_time = end_time - start_time

    with open(os.path.join(os.path.join(args.save_path, args.loss),f"{model_name}",f"runtime_log_{model_name}.txt"), "a") as f:
        f.write(f"运行设置如下：\n")
        f.write(f"    保存路径为:{args.save_path}\n")
        f.write(f"    使用的模型为：{args.surrogate_model}\n")
        f.write(f"    生成图片类别范围：{args.start_num_classes}-{args.end_num_classes}\n")
        f.write(f"    每个类别生成图片数量：{args.create_img_num}\n")
        f.write(f"    图像置信度阈值：{args.flip_confid}")
        f.write(f"运行时间：{elapsed_time:.6f} 秒\n")


     
