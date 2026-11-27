import torch
import os
import re
import json
import platform
import torchvision.transforms as transforms

from copy import deepcopy
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from .artifitial_imgs import get_jigsaw, curriculum_strategy_jigsaw

datasets_paths = {
                "IMAGENET":r"./dataset/imagenet",
                "NIPS2017": r"/mnt/experiment_data/tanzhi/PSP_UAP/wmj/dataset/Nips2017/images",
                "Generation_images":r"./Create_data/artifitial_imgs/focus_logit(max)",   # 合成数据的路径
                }

def pre_caption(caption,max_words):
    caption = re.sub(
        r"([,.'!?\"()*#:;~])",
        '',
        caption.lower(),
    ).replace('-', ' ').replace('/', ' ').replace('<person>', 'person')

    caption = re.sub(
        r"\s{2,}",
        ' ',
        caption,
    )
    caption = caption.rstrip('\n') 
    caption = caption.strip(' ')

    # truncate caption
    caption_words = caption.split(' ')
    if len(caption_words)>max_words:
        caption = ' '.join(caption_words[:max_words])
            
    return caption

class pair_dataset(Dataset):
    def __init__(self, ann_file, transform, image_root, max_words=30):
        self.ann = json.load(open(ann_file, 'r'))
        self.transform = transform
        self.image_root = image_root
        self.max_words = max_words

        self.text = []
        self.image = []

        self.txt2img = {}   # 文本索引-图像索引
        self.img2txt = {}   # 图像索引-文本索引

        txt_id = 0
        for i, ann in enumerate(self.ann):
            self.img2txt[i] = []
            for j, caption in enumerate(ann['caption']):
                self.image.append(ann['image'])
                self.text.append(pre_caption(caption, self.max_words))
                self.txt2img[txt_id] = i
                self.img2txt[i].append(txt_id)
                txt_id += 1

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        image_path = os.path.join(self.image_root, self.image[index])
        image = Image.open(image_path).convert('RGB')
        image = self.transform(image)
        text = self.text[index]

        return image, text

class InfiniteIterator():
    def __init__(self, args=None, generator=None, length=9999999999):
        self.length = length  # 模拟数据集长度
        self.generator = generator
        self.args = deepcopy(args)  # 保存为内置参数
        self.iter_num = 0
    def __iter__(self):
        return self
    def __next__(self):
        if self.generator and self.args:
            shape = torch.rand((1, 3, self.args.delta_size, self.args.delta_size), dtype=torch.float32)
            if self.args.curriculum_strategy:
                self.args = curriculum_strategy_jigsaw(self.iter_num,self.args)
                self.iter_num += 1
            img = self.generator(shape,self.args)
            label = None
            return img, label
        else:
            return None, None
    def __len__(self):
        return self.length
    

def get_data_loader(dataset_path, 
                    dataset_name="Unknown", 
                    size=224, 
                    batch_size=20,
                    num_workers=0,
                    shuffle=False,
                    analyze=False,
                    args=None):
    """
    Returns a dataLoader with validation or test images for dataset name.
    注意！对于数据序号不全的，要使用idx_to_class！
    """

    num_workers = min(num_workers, os.cpu_count() // 2)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    # 加载数据集
    if dataset_name == "CIFAR10":
        dataset = datasets.CIFAR10(root=dataset_path, train=True, download=True, transform=transform)
    elif dataset_name == "CIFAR100":
        dataset = datasets.CIFAR100(root=dataset_path, train=True, download=True, transform=transform)
    elif dataset_name == "jigsaw":
        return InfiniteIterator(args=args, generator=get_jigsaw)
    else:   # 其他pytorch格式的数据集
        dataset = datasets.ImageFolder(
                dataset_path,
                transform=transform
                )
    try:
        dataset.idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}  
    except:
        dataset.idx_to_class = None

    if num_workers > 0:
        persistent_workers = True
    else:
        persistent_workers = False

    if analyze == True:
        dataset_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                num_workers=num_workers, pin_memory=True, persistent_workers=persistent_workers)
        dataset_loader.idx_to_class = dataset.idx_to_class    
        return dataset_loader
    
    train_len = int(0.8 * len(dataset))
    val_len = min(int(0.2 * len(dataset)),1000)
    if (train_len + val_len) < len(dataset):    # 差值补全到训练集
        train_len += len(dataset)-(train_len + val_len)

    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_len,val_len])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle,
                                num_workers=num_workers, pin_memory=True, persistent_workers=persistent_workers)
    train_loader.idx_to_class = dataset.idx_to_class
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle,
                                num_workers=num_workers, pin_memory=True, persistent_workers=persistent_workers)
    val_loader.idx_to_class = dataset.idx_to_class                            

    return train_loader,val_loader
