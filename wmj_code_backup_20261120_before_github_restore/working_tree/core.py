import os
import copy
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim

import numpy as np

from tqdm import tqdm

from functions import (get_gauss_prior, get_jigsaw, 
                       curriculum_strategy_gauss, curriculum_strategy_jigsaw)

from dataset.dataset_loader import InfiniteIterator, get_data_loader

from model.aux_model.VariableForwardModel import VariableForwardAuxModel
from model.aux_model.static_export import export_static_aux_model

# from utils.adv_train import *
from utils.args import get_aux_args 
from utils.loss_function import get_loss



def get_uap(args, uap):
    if isinstance(uap,nn.Module):   # 如果是生成器
        uap = uap()    # 使用生成器获取用于计算的UAP
    else:
        uap = uap
    return uap

def get_fooling_rate(model, delta, data_loader, device, show=None):
    """
    Computes the fooling rate of the UAP on the dataset.
    """
    flipped = 0
    total = 0
    max_iter = 5000 # 测试100个batch
    max_iter = range(max_iter)

    if show:
        if len(max_iter) < len(data_loader):
            max_iter = tqdm(max_iter, ascii=True)
            iter_print = max_iter
        else:
            data_loader = tqdm(data_loader, total=len(data_loader), ascii=True)
            iter_print = data_loader

    model.eval()
    with torch.no_grad():
        for idx,batch in zip(max_iter,data_loader):
            images, _ = batch
            images = images.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            adv_images = torch.add(delta, images).clamp(0, 1)
            adv_outputs = model(adv_images)

            _, adv_predicted = torch.max(adv_outputs.data, 1)

            total += images.size(0)
            flipped += (predicted != adv_predicted).sum().item()
    return flipped / total

def get_aux_acc(aux_model, 
                raw_model,
                data_loader, 
                device, 
                show=None):
    """
    在数据集上计算辅助模型的准确率
    """
    flipped = 0
    total = 0
    max_iter = 100 # 最多测试100个batch
    max_iter = range(max_iter)

    if show:
        if len(max_iter) < len(data_loader):
            max_iter = tqdm(max_iter)
            iter_print = max_iter
        else:
            data_loader = tqdm(data_loader,total=len(data_loader))
            iter_print = data_loader

    aux_model.eval()
    if raw_model is not None:
        raw_model.eval()

    with torch.no_grad():
        for idx,batch in zip(max_iter,data_loader):
            images, labels = batch
            images = images.to(device)

            if raw_model is None:
                labels = labels.to(device)
            else:
                raw_outputs = raw_model(images)
                _, labels = torch.max(raw_outputs.data, 1)

            aux_outputs = aux_model(images)
            _, aux_predicted = torch.max(aux_outputs.data, 1)

            total += images.size(0)
            flipped += (aux_predicted == labels).sum().item()
            iter_print.set_description(f"acc:{(aux_predicted == labels).sum().item() / images.size(0) * 100:.2f}%")
    return flipped / total

def get_rate_of_saturation(delta, xi):
    """
    Returns the proportion of pixels in delta
    that have reached the max-norm limit xi
    """
    return np.sum(np.equal(np.abs(delta), xi)) / np.size(delta)

def Get_AE_UAP(models, raw_args, device, prior=None, break_=False): #生成uap
    """
    Compute the UAP with the truncated ratio maximization.
    Return a single UAP tensor.
    """
    # 设置基础参数
    args = copy.deepcopy(raw_args)  # 复制一份专供训练用的参数
    max_iter = args.max_iter  
    size = args.delta_size

    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False

    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0
    iter_num = 0

    xi_min = -args.epsilon
    xi_max = args.epsilon

    raw_uap = (xi_min - xi_max) * torch.rand((1, 3, size, size), dtype=torch.float32, device=device) + xi_max  #生成随机扰动
    raw_uap.requires_grad = True
    optimizer = optim.Adam([raw_uap], lr=args.uap_lr) #设置优化器
    
    ######################### 数据集设置 ##########################
    print("正在加载数据集。。。。。。") 
    if args.train_dataset_path: # 如果有路径可加载
        train_loader = get_data_loader(args.train_dataset_path,dataset_name=args.train_dataset_name,
                                       size=args.inputs_size,batch_size=args.prior_batch,
                                       num_workers=args.num_workers,shuffle=True,analyze=True)  # 分割作为验证集
        _, val_loader = get_data_loader(args.val_dataset_path,dataset_name=args.val_dataset_name,
                                        size=args.inputs_size,batch_size=args.prior_batch,
                                        num_workers=args.num_workers,shuffle=True)  # 分割作为验证集
    
    else:        
        train_loader = InfiniteIterator()  # 生成空迭代器
        _, val_loader = get_data_loader(args.val_dataset_path,dataset_name=args.val_dataset_name,
                                        size=args.inputs_size,batch_size=args.prior_batch,
                                        num_workers=args.num_workers,shuffle=True)    # 从训练数据中分割一部分作为验证集

    ######################### 辅助模型数据集设置 ##########################
    if args.aux_train_dataset_path and args.self_ensemble_mode: # 如果有路径可加载
        aux_train_loader = get_data_loader(args.aux_train_dataset_path,dataset_name=args.aux_train_dataset_name,
                                       size=args.inputs_size,batch_size=args.aux_train_batch_size,
                                       num_workers=args.num_workers,shuffle=True,analyze=True)  # 分割作为验证集
        _, aux_val_loader = get_data_loader(args.aux_train_dataset_path,dataset_name=args.aux_train_dataset_name,
                                        size=args.inputs_size,batch_size=args.aux_train_batch_size,
                                        num_workers=args.num_workers,shuffle=True)  # 分割作为验证集
    else:
        aux_train_loader=None
        aux_val_loader=None

    ######################### 辅助模型设置 ##########################
    if isinstance(models,list):
        raw_model_set = models
    else:
        raw_model_set = [models]  # 创建辅助模型集

    raw_model_num = len(raw_model_set)
    model_set = []  # 模型集
    ensemble_model_set = []  # 集成模型集
    aux_model_set = []
    for model_id, raw_model in zip(range(raw_model_num),raw_model_set): # 根据源模型逐个生成辅助模型
        raw_model.eval()
        if args.raw_model_ensemble or args.self_ensemble_mode is None: # 开启原模型集或未启用自集成策略都需要原模型
            aux_model_set.append(raw_model)
        if args.self_ensemble_mode is None:
            break
        elif args.self_ensemble_mode == "SPS":
            for i in range(args.aux_model_num):
                aux_model_id = i + model_id * args.aux_model_num   #  
                aux_model_mode = get_aux_args(args.aux_model_mode,aux_model_id)    # args.aux_model_mode.split(",")[i]
                aux_model_train_dataset = get_aux_args(args.aux_train_dataset_name,aux_model_id)# args.aux_train_dataset_name.split(",")[i]
                aux_model_train_mode = get_aux_args(args.aux_model_train_mode,aux_model_id)    # args.aux_model_train_mode.split(",")[i]
                aux_model_teacher_mode = get_aux_args(args.teacher_mode,aux_model_id)  # args.teacher_mode.split(",")[i]
                aux_train_epochs = get_aux_args(args.aux_train_epochs, aux_model_id)
                aux_model_normalizer = get_aux_args(getattr(args, "Normalizer_mode", "normal"), aux_model_id)

                if args.teacher_train_mode == "auto":  # 自动设置
                    aux_model_teacher_train_mode = None
                else:
                    aux_model_teacher_train_mode = get_aux_args(args.teacher_train_mode,aux_model_id)    # args.teacher_train_mode.split(",")[i]
                    

                aux_model_random_weight = bool(get_aux_args(args.aux_model_random_weights,aux_model_id)) # args.aux_model_random_weights.split(",")[i]
                aux_model_prune_rate = float(get_aux_args(args.aux_model_prune_rate,aux_model_id))  # 辅助模型裁剪率必须逐个设置
                aux_model_classes_num = int(get_aux_args(args.aux_model_classes_num,aux_model_id))   # args.aux_model_classes_num.split(",")[i]
                aux_models_weight_path = args.aux_checkpoints_path
                
                if args.aux_loss_weight == "auto":  # 自动设置平均权重
                    loss_weight = round(1/args.aux_model_num,4)
                else:
                    loss_weight = float(get_aux_args(args.aux_loss_weight,aux_model_id)) # args.aux_loss_weight.split(",")[i]
                
                layers_type = get_aux_args(args.aux_model_layer_type,aux_model_id)  # args.aux_model_layer_type.split(",")[i]

                print(f"正在创建辅助模型.辅助模型类型为{aux_model_mode}")

                aux_model = VariableForwardAuxModel(
                                            model = raw_model,
                                            model_name = raw_model.name,
                                            normalizer = aux_model_normalizer,
                                            model_mode = aux_model_mode,
                                            train_epochs = aux_train_epochs,
                                            train_mode = aux_model_train_mode,
                                            train_dataset = aux_model_train_dataset,
                                            train_dataloader = aux_train_loader,
                                            val_dataloader = aux_val_loader,
                                            model_teacher_mode = aux_model_teacher_mode,
                                            model_teacher_train_mode = aux_model_teacher_train_mode,
                                            random_weights = aux_model_random_weight,
                                            model_prune_rate = aux_model_prune_rate,
                                            aux_classes_num = aux_model_classes_num,
                                            loss_weight = loss_weight,
                                            layers_type = layers_type,
                                            aux_models_weight_path=aux_models_weight_path,
                                            device = device,
                                            )

                # VariableForwardAuxModel 的构造过程会完成辅助模型组件的
                # 加载或训练。可选地将此时的完整模型直接保存为单个文件。
                aux_model_output_dir = getattr(args, "aux_model_output_dir", None)
                if aux_model_output_dir:
                    os.makedirs(aux_model_output_dir, exist_ok=True)
                    safe_model_name = raw_model.name.replace("/", "_").replace(" ", "_")
                    safe_mode_name = aux_model.mode.replace("+", "_").replace("/", "_")
                    base_name = (
                        f"{safe_model_name}_{safe_mode_name}_"
                        f"layer{aux_model.feature_layer_idx}_aux{aux_model_id}"
                    )
                    aux_model_output_path = os.path.join(
                        aux_model_output_dir,
                        f"{base_name}.pth",
                    )
                    duplicate_index = 1
                    while os.path.exists(aux_model_output_path):
                        aux_model_output_path = os.path.join(
                            aux_model_output_dir,
                            f"{base_name}_{duplicate_index}.pth",
                        )
                        duplicate_index += 1
                    # raw_model 是辅助模型蒸馏阶段使用的教师副本，
                    # UAP 训练/推理时不会通过它计算辅助模型损失。
                    # 保存时临时移除教师副本，避免将两份完整 backbone
                    # 写入同一个文件；保存后恢复，不影响当前运行。
                    teacher_model = aux_model.__dict__.pop("raw_model", None)
                    try:
                        torch.save(aux_model, aux_model_output_path)
                    finally:
                        if teacher_model is not None:
                            aux_model.__dict__["raw_model"] = teacher_model
                    print(
                        f"辅助模型（不含蒸馏教师副本）已保存到："
                        f"{aux_model_output_path}"
                    )

                # Optional deployment export: replace the generic hook-based
                # wrapper with a fixed inference graph and verify identical
                # logits before writing the state-dict checkpoint.
                if getattr(args, "export_static_aux_model", False):
                    static_output_dir = getattr(
                        args,
                        "static_aux_output_dir",
                        os.path.join("result", "static_aux_models"),
                    )
                    os.makedirs(static_output_dir, exist_ok=True)
                    safe_model_name = raw_model.name.replace("/", "_").replace(" ", "_")
                    safe_mode_name = aux_model.mode.replace("+", "_").replace("/", "_")
                    static_base_name = (
                        f"{safe_model_name}_{safe_mode_name}_"
                        f"layer{aux_model.feature_layer_idx}_aux{aux_model_id}_static"
                    )
                    static_output_path = os.path.join(
                        static_output_dir,
                        f"{static_base_name}.pth",
                    )
                    duplicate_index = 1
                    while os.path.exists(static_output_path):
                        static_output_path = os.path.join(
                            static_output_dir,
                            f"{static_base_name}_{duplicate_index}.pth",
                        )
                        duplicate_index += 1

                    print("正在导出并验证静态辅助模型……")
                    static_report = export_static_aux_model(
                        aux_model,
                        static_output_path,
                        source_description=(
                            f"AE-UAP in-memory model: {raw_model.name}, "
                            f"mode={aux_model.mode}, aux_id={aux_model_id}"
                        ),
                        validation_trials=getattr(args, "static_aux_validation_trials", 3),
                        validation_batch_size=1,
                        validation_seed=args.seed,
                    )
                    print(f"静态辅助模型已保存到：{static_output_path}")
                    print(
                        "静态导出验证通过："
                        f"max_abs={static_report['overall_max_abs_error']:.8g}, "
                        f"min_cosine={static_report['minimum_cosine_similarity']:.8g}, "
                        f"top1={static_report['top1_agreement']:.2%}"
                    )

                aux_model_set.append(aux_model)
        else:
            raise ValueError(f"未知的自集成策略{args.self_ensemble_mode}！")
        
    model_set.extend(aux_model_set)     # 将辅助模型加入模型集
    if args.append_model_name:
        model_set.append(args.append_model)

    print(f"模型集数量为:{len(model_set)}")
    
    if break_:
        return get_uap(args,raw_uap)  # 训练模型权重时使用
        
    if len(model_set) > 1:
        all_model_set = (model_set+ensemble_model_set)
    else:
        model_set[0].loss_weight = 1    # 损失权重修正
        all_model_set = (model_set)

    for model in (all_model_set):   # 显示所有模型
        model.loss_weight = 1 / len(all_model_set)
        print(f"model:{model.name}: loss_weight:{model.loss_weight} layer:{model.feature_layer_idx} layers_type:{model.layers_type} mode:{model.mode} ")
        print(f"    Normalizer:{model.normalizer}")
    

    ######################### UAP训练阶段 ##########################
    for epoch in range(args.epochs):    
        print(f"开始第 {epoch+1} 轮训练。。。")
        max_iter_list = range(max_iter) # 初始化迭代计数器
        if len(max_iter_list) < len(train_loader):
            iter_print = tqdm(max_iter_list, ascii=True)
        else:
            iter_print = tqdm(range(len(train_loader)), total=len(train_loader), ascii=True)

        for _, (imgs, labels), _ in zip(max_iter_list,train_loader,iter_print):  
            iter_num += 1
            iter_since_last_fooling += 1

            if isinstance(imgs,torch.Tensor): 
                imgs = imgs.to(device)
                
            if isinstance(labels,torch.Tensor):
                labels = labels.to(device)

            # UAP处理
            uap_tensor = get_uap(args, raw_uap)
            aug_uap = uap_tensor
            
            # 干净样本处理
            if prior != None:
                if prior == 'gauss':    # 生成随机部分
                    if args.curriculum_strategy:
                        args = curriculum_strategy_gauss(iter_num,args) # 根据结果微调参数
                    random_batch = get_gauss_prior(args=args).to(device)
                    true_labels = torch.argmax(raw_model_set[0](random_batch).data, dim=1).to(device)  # 生成虚拟标签
                elif prior == 'jigsaw':
                    if args.curriculum_strategy:
                        args = curriculum_strategy_jigsaw(iter_num,args)
                    uap_shape = torch.rand(1, 3, size, size).to(device)
                    random_batch = get_jigsaw(uap_shape,args).to(device)
                    true_labels = torch.argmax(raw_model_set[0](random_batch).data, 1).to(device) # 生成虚拟标签
                else: # 使用加载图像
                    random_batch = imgs 
                    try:
                        if prior == 'IMAGENET' or prior == 'flickr30k':
                            true_labels = labels
                        else:
                            true_labels = torch.tensor([int(train_loader.idx_to_class[label.item()]) for label in labels]).to(device)
                    except:
                        true_labels = labels
    
                if random_batch != None:  # 将扰动添加到图像中
                    example_prior = torch.add(aug_uap, random_batch.to(device)).clamp(0, 1)
                else:
                    raise ValueError("训练图像未加载成功！")
            else:   # 直接使用uap
                example_prior = aug_uap.clamp(0, 1)

            # 损失函数计算
            if args.loss_ensemble_mode == "loss":    # 使用loss集成
                loss_set = []
                for aux_model in model_set:
                    if hasattr(aux_model,"get_random_features_idx"):
                        aux_model.feature_layer_idx = aux_model.get_random_features_idx()
                    loss = get_loss(args,aux_model,aug_uap,random_batch,example_prior,args.loss_function,true_labels)
                    loss_set.append([loss,aux_model.loss_weight])   # 记录损失函数值及其权重
                final_loss = 0.0000
                for loss,loss_weight in loss_set:    # 加权计算损失函数
                    final_loss += (loss*loss_weight)
                final_loss.backward() # 根据损失自动计算梯度
            else:
                assert 0,f"未知的损失计算方式{args.loss_ensemble_mode}！"

            # 梯度检测
            if 0:
                print("uap.grad is None:", raw_uap.grad is None)
                print("uap.grad mean:", raw_uap.grad.abs().mean().item() if raw_uap.grad is not None else None)
                print("uap.grad max :", raw_uap.grad.abs().max().item() if raw_uap.grad is not None else None)
                print("\n")
            
            optimizer.step()    #优化扰动
            optimizer.zero_grad()
            iter_print.set_description(f"loss:{final_loss:.9f}")   #更新描述器

            # 裁剪uap满足范数限制
            with torch.no_grad():
                if isinstance(raw_uap,torch.Tensor):   # 如果是生成器
                    raw_uap.clamp_(xi_min, xi_max)

            # 如果达到饱和阈值，每200次迭代就测量一次愚弄率, 否则每400次迭代测量一次愚弄率。
            if args.sat_update and isinstance(raw_uap, torch.Tensor):    # 计算在截断（clamped）的无目标攻击（UAP）上的饱和率
                sat_prev = np.copy(sat)
                sat = get_rate_of_saturation(raw_uap.cpu().detach().numpy(), xi_max)
                sat_change = np.abs(sat - sat_prev)

                if sat_change < sat_threshold and sat > sat_min:
                    sat_should_rescale = True
                
                if sat_should_rescale:  # 如果uap已经饱和，则进行压缩
                    if iter_since_last_best < args.patience_interval - 1:
                        with torch.no_grad():
                            raw_uap.data = raw_uap.data / 2
                    else:
                        with torch.no_grad():
                            raw_uap.data = raw_uap.data * 0.8           
                    sat_should_rescale = False
            
            if (args.epochs <= 1) and (iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200)):
                iter_since_last_fooling = 0

                if args.show_details:
                    print("\n正在测试最新的攻击成功率...")

                current_fooling_rate = get_fooling_rate(raw_model_set[0], torch.clamp(get_uap(args,raw_uap),xi_min,xi_max), val_loader, device, args.show_details)
                if args.show_details:
                    print(f"\n最新的攻击成功率为: {current_fooling_rate*100}%")

                if current_fooling_rate > best_fooling_rate:
                    if args.show_details:
                        print(f"当前最高攻击成功率为: {current_fooling_rate*100}%")
                    best_fooling_rate = current_fooling_rate
                else:
                    iter_since_last_best += 1
                
                if iter_since_last_best >= args.patience_interval:  # 如果在patience_interval次迭代后最佳愚弄率没有被超越，那么训练被视为完成
                    break
        
        if (args.epochs > 1): # 每个epoch检查一次
            if args.show_details:
                print(f"\n正在测试模型{raw_model_set[0].name}最新的攻击成功率...")

            current_fooling_rate = get_fooling_rate(raw_model_set[0], torch.clamp(get_uap(args,raw_uap),xi_min,xi_max), val_loader, device, args.show_details)
            if args.show_details:
                print(f"\n最新的攻击成功率为: {current_fooling_rate*100}%")

            if current_fooling_rate > best_fooling_rate:
                iter_since_last_best = 0    # 重置计数器
                if args.show_details:
                    print(f"当前最高攻击成功率为: {current_fooling_rate*100}%")
                best_fooling_rate = current_fooling_rate
            else:
                iter_since_last_best += 1

            if hasattr(args, 'val_model_set'):
                for val_model in args.val_model_set:
                    val_fooling_rate = get_fooling_rate(val_model, torch.clamp(get_uap(args,raw_uap),xi_min,xi_max), val_loader, device, args.show_details)
                    print(f'在{args.surrogate_model}上生成的UAP对验证模型{val_model.name}的攻击成功率为 {val_fooling_rate*100:.2f}%')

            if iter_since_last_best >= args.patience_interval:
                break    

        if args.save_result:
            # 原本的路径（到 Cache）
            base_path = os.path.join(
                args.save_path,
                "uap",
                args.surrogate_model.replace(r'/', ' '),
                args.train_dataset_name,
                "Cache"
            )
            idx = 0
            path = os.path.join(base_path, str(idx))
            while os.path.exists(path):
                idx += 1
                path = os.path.join(base_path, str(idx))
            try:
                os.makedirs(path, exist_ok=False)
                if args.uap_path is None:
                    print("正在保存uap")
                    file_name = f"{epoch}_{current_fooling_rate*100}%"
                    np.save(
                        os.path.join(path, file_name),
                        get_uap(args, raw_uap).cpu().detach().numpy()
                    )
                print("\n")
            except Exception as reason:
                print(reason)

    return get_uap(args, raw_uap)
    
    
    
