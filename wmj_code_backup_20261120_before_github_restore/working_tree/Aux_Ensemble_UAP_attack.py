import argparse
import warnings
import datetime
import sys
import os
import random
# os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"   # 针对4090显存溢出


import torch
import numpy as np

from core import Get_AE_UAP, get_fooling_rate
from functions import select_cuda_device, load_uap, save_image 

from utils.args import set_best_args, print_args, check_args, get_aux_args
from model.aux_model.VariableForwardModel import VariableForwardAuxModel
from model.model_loader.loader import prepare_for_model
from dataset.dataset_loader import datasets_paths, get_data_loader

warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.")
warnings.filterwarnings("ignore", message="Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future.")


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class DualOutput:
    def __init__(self, file_name):
        self.file = open(file_name, "w")
        
    def write(self, message):
        self.file.write(message)  # 写入文件
        sys.__stdout__.write(message)  # 写入终端
        
    def flush(self):
        self.file.flush()
        sys.__stdout__.flush()

def main():
    parser = argparse.ArgumentParser()

    # uap训练及优化设置
    parser.add_argument('--show_details', default=True, type=str2bool,help='显示进度条，提示等细节')
    parser.add_argument('--save_result', default=True, type=str2bool,help='是否保存生成的UAP')
    parser.add_argument('--auto_set', default=True, type=str2bool,help='是否自动设置每种攻击方法的最优参数')
    parser.add_argument('--experiment_title', default='default', 
                        type=str, help='保存记录时的实验标题')
    parser.add_argument('--seed', type=int, default=255, help='随机种子')
    parser.add_argument('--surrogate_model', default='deit_base_patch16_224',help='替代模型，例如 vgg19,CLIP')
    parser.add_argument('--target_model', default='alexnet,vgg16,vgg19,resnet101,resnet152,'
                                                  'googlenet,densenet121,inception-v3,'
                                                  'vit_base_patch16_224,deit_base_patch16_224',
                                                   help='目标模型(支持测试多个,用,分割)')
    parser.add_argument('--batch_size', type=int, default=100,help='用于测试的数据批次大小')
    parser.add_argument('--num_workers', type=int, default=16,help='用于读取数据的线程数量')
    parser.add_argument('--epochs', type=int, default=1,help='训练多少个epochs')
    parser.add_argument('--max_iter', type=int, default=10000,help='生成UAP的最大迭代次数')
    parser.add_argument('--patience_interval', type=int, default=5,help='等待验证收敛的迭代次数')
    parser.add_argument('--sat_update', default=True, type=bool,help='饱和率修正开启')
    parser.add_argument('--loss_function', default="MDM", 
                        choices=["MDM"],
                        help="优化采用的损失函数类型, 多个损失函数的集成使用','分隔，不要添加空格！")   
    
    # 训练数据相关
    parser.add_argument('--train_dataset_name', default="jigsaw", 
                                                choices=["jigsaw","gauss","IMAGENET","Generation_images"], 
                                                help='训练数据集的名称')
    parser.add_argument('--train_dataset_path', default=None, type=str, help='训练数据集的路径，根据数据集名称自动设置')
    parser.add_argument('--val_dataset_name', default="IMAGENET", type=str, help='验证数据集的名称')
    parser.add_argument('--val_dataset_path', default=None, type=str, help='验证数据集的路径，根据数据集名称自动设置')
    parser.add_argument('--test_dataset_name', default=r"NIPS2017", type=str, help='测试数据集的名称')
    parser.add_argument('--test_dataset_path', default=None, type=str, help='测试数据集的路径，根据数据集名称自动设置')
    parser.add_argument('--inputs_size', default=224, type=int, help='训练图像的尺寸')
    parser.add_argument('--prior_batch', default=20, type=int, help='训练数据的批次大小') 

    # 噪声替代数据相关
    parser.add_argument('--curriculum_strategy', default=1, type=bool,help='人工图像的课程学习策略')
    parser.add_argument('--std', default=50, type=int, help='初始化高斯噪声的标准差')
    parser.add_argument('--gauss_t0', default=4200, type=int, help='调整高斯噪声标准差增长率的阈值')
    parser.add_argument('--gauss_gamma', default=10, type=int, help='步长（高斯）')
    parser.add_argument('--jigsaw_filter', default=True, type=bool, help='生成拼图时是否使用中值滤波平滑')
    parser.add_argument('--fre', default=15, help='初始化拼图图像的频率')
    parser.add_argument('--jigsaw_t0', default=600, type=int, help='调整拼图图像频率增长率的阈值')
    parser.add_argument('--jigsaw_gamma', default=1, type=int, help='步长（拼图）')
    parser.add_argument('--jigsaw_end_iter', default=4200, type=int, help='停止增加频率的迭代次数（拼图）')

    # uap生成相关
    parser.add_argument('--uap_path', default=None,help='UAP 的路径')
    parser.add_argument('--epsilon', default=10/255,help='UAP的无限范数限制')
    parser.add_argument('--delta_size', default=224,help='UAP 的尺寸')
    parser.add_argument('--uap_lr', default=0.1,help='UAP 的学习率')

    # MDM相关
    parser.add_argument('--diff_type', default="COS", type=str, help='计算特征差异的方式')
    parser.add_argument('--auto_set_truncate', default=True, type=bool, help='自动设置截断率')
    parser.add_argument('--truncate_layer_rate', default="1", type=str, help='替代模型计算损失时使用层的比例')
    parser.add_argument('--layer_min', default=0, type=str2bool, help='是否对指定层之外的其他层进行最小化')
    parser.add_argument('--layer_reverse', default=0, type=str2bool, help='是否反向取层,保留替代模型深层特征而截断浅层特征')   
    
    # 辅助模型相关
    parser.add_argument('--self_ensemble_mode', default="SPS",
                        choices=[None, "SPS"], 
                        help='自集成增强模式')
    parser.add_argument('--aux_checkpoints_path', type=str, default="Checkpoints/aux_model_weight",help='辅助模型权重保存路径')
    parser.add_argument('--aux_model_output_dir', type=str, default=None,
                        help='完整辅助模型保存目录；未设置时不额外保存完整模型')
    parser.add_argument('--export_static_aux_model', action='store_true',
                        help='训练辅助模型后，额外导出经过输出一致性验证的静态模型')
    parser.add_argument('--static_aux_output_dir', type=str,
                        default='result/static_aux_models',
                        help='静态辅助模型及验证报告的保存目录')
    parser.add_argument('--static_aux_validation_trials', type=int, default=3,
                        help='动态模型与静态模型输出一致性验证次数')
    parser.add_argument('--loss_ensemble_mode', default="loss", choices=["loss","logit"], help='集成计算损失的方式')
    parser.add_argument('--raw_model_ensemble', default=True, type=bool,help='使用源模型进行集成')
    parser.add_argument('--Normalizer_mode', default="normal", choices=["normal","random"], help='构建辅助模型归一化层的方式')
    parser.add_argument('--aux_model_num', default=1, type=int,help='辅助模型数量')
    parser.add_argument('--aux_loss_function', default="auto", choices=["target_ce","target_confidence","target_margin","untarget_ce","untarget_cos","Trmuap","GD-uap"],help='辅助模型使用哪种损失函数')
    parser.add_argument('--auto_set_prune', default=True, type=bool, help='是否自动设置裁剪率')
    parser.add_argument('--aux_loss_weight', type=str, default="0.5" ,help='辅助模型损失权重')
    parser.add_argument('--aux_model_prune_rate', type=str, default="0.5",help='辅助模型裁剪层保留的百分比')
    parser.add_argument('--aux_model_layer_type', default="auto", choices=["auto","conv"],help='辅助模型获取输出层的类别')
    parser.add_argument('--aux_model_mode', type=str, default="feature_skip+classifier", 
                        choices=["conv_skip","conv_insert","feature_skip","classifier"], 
                        help='辅助模型类型，修改分类器还是卷积层,用+分割(支持自动设置)')
    parser.add_argument('--aux_model_classes_num', type=str, default="1000",help='辅助模型分类器的输出类别数量')
    parser.add_argument('--aux_model_random_weights', default=False, type=str2bool, help='是否使用随机权重')

    # SPS辅助模型训练相关
    parser.add_argument('--aux_train_dataset_name', default="Generation_images", 
                        choices=["IMAGENET","Generation_images"], help='训练辅助模型时使用的图像')
    parser.add_argument('--aux_train_dataset_path', default=None, help='训练辅助模型时使用的数据集路径，自动设置')
    parser.add_argument('--aux_train_batch_size', default=25, type=int, help='辅助模型训练的批量')
    parser.add_argument('--aux_model_train_mode', default=r"distillation", type=str, 
                        choices=["FGSM","PGD","ATAS","distillation","diff_ce","diff_kl","diff_cos"], help='辅助模型训练的损失函数')
    parser.add_argument('--teacher_mode', default="raw", type=str, help='辅助模型蒸馏训练的教师模型类别')
    parser.add_argument('--teacher_train_mode', default="raw", type=str, help='教师模型的训练模式')
    parser.add_argument('--aux_train_epochs', default=20, type=int, help='辅助模型训练的epoch（整数）')
  

    args = parser.parse_args()

    args.load_datasets = datasets_paths
    
    # 设置随机种子
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True 
    set_seed(args.seed)

    available_device = select_cuda_device(1000)
    device = (available_device if available_device else "cpu")

    now_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S").replace(':','.')
    args.now_time = now_time

    additional_remark = (args.experiment_title or 'default').strip()
    
    save_path = os.path.join("result",args.loss_function,f"{now_time}")
    args.save_path = save_path
    os.makedirs(save_path, exist_ok=True)
    sys.stdout = DualOutput(os.path.join(save_path,f"{additional_remark}_log.txt"))   # 使用自定义的 DualOutput 类

    # 检查并根据预设配置修改参数
    args = set_best_args(args)   
    args = check_args(args)
    
    # 参数设置显示
    print(f"当前时间为：{now_time}")
    print(f"当前设备为：{device}")          
    print_args(args)
    print("\n")

    # 准备源模型,验证模型和目标模型
    print("正在加载源模型和目标模型。。。。。。")
    surrogate_model_set = []
    for idx,model_name in enumerate(args.surrogate_model.split(",")):
        raw_model = prepare_for_model(args,model_name,device,pretrained=True) # 获取源模型，并定义输入尺寸
        surrogate_model = VariableForwardAuxModel(raw_model,model_name,
                            truncate_layer_rate = float(get_aux_args(args.truncate_layer_rate,idx)),
                            device = device)
        surrogate_model_set.append(surrogate_model)
    
    print("正在加载验证模型")
    val_model_name_list = 'resnet50'
    val_model_set = []
    for idx,model_name in enumerate(val_model_name_list.split(",")):
        if model_name in args.surrogate_model:
            continue
        raw_val_model = prepare_for_model(args,model_name,device,pretrained=True) #获取源模型，并定义输入尺寸
        val_model = VariableForwardAuxModel(raw_val_model,model_name,
                            truncate_layer_rate = float(get_aux_args(args.truncate_layer_rate,idx)),
                            device = device)
        val_model_set.append(val_model)
    args.val_model_set = val_model_set

    print("正在加载测试集。。。。。。")
    test_dataloader = get_data_loader(args.test_dataset_path, size=args.inputs_size, 
                                      batch_size=args.batch_size, num_workers=args.num_workers, 
                                      shuffle=True, analyze=True)
    args.test_dataloader = test_dataloader

    # 生成uap或从文件里加载  
    if args.uap_path == None:   # 如果没有提供uap路径
        uap = Get_AE_UAP(surrogate_model_set, args, device,prior=args.train_dataset_name)
        print(f'替代模型 {args.surrogate_model} 的UAP已经生成,特征值为{uap.sum()}')
    else:
        print(f"正在加载UAP{args.uap_path}!")
        uap = load_uap(args.uap_path,device)

    if args.save_result:
        path = os.path.join("result",args.loss_function,now_time,"uap",args.train_dataset_name,args.surrogate_model.replace(r'/',' '))
        try:
            os.makedirs(path, exist_ok=True)
            if args.uap_path == None:
                print("正在保存uap")
                save_image(path,"vision_uap",uap*255,labels=None)
                np.save(os.path.join(path,args.surrogate_model.replace(r'/',' ')), uap.cpu().detach().numpy())
            print("\n")
        except Exception as reason:
            print(reason)

    transfering_fooling_rate = []
    if not isinstance(args.target_model,list):  # 只有单个目标模型
        args.target_model = [args.target_model] # 包装为列表
    for target_model_name in args.target_model:
        try:    # 重新加载模型，避免优化过程中替代模型被污染
            target_model = prepare_for_model(args,target_model_name,device)    #获取目标模型
            target_model = VariableForwardAuxModel(target_model,target_model_name,truncate_layer_rate = 1,device = device)
            black_fooling_rate = get_fooling_rate(target_model,torch.clamp(uap,-args.epsilon,args.epsilon),test_dataloader,device,show=args.show_details)
            transfering_fooling_rate.append(black_fooling_rate)
            print(f'在{args.surrogate_model}上生成的UAP对目标模型{target_model_name}的攻击成功率为 {black_fooling_rate*100:.2f}%')
        except Exception as e:
            print(f"模型加载出错：{e}")
            continue
    transfering_fooling_rate_avg = sum(transfering_fooling_rate)/len(transfering_fooling_rate)
    print(f"黑盒攻击平均成功率为 {transfering_fooling_rate_avg*100:.2f}%")


if __name__ == '__main__':
    main()
