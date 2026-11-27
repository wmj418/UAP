import torch
import os
import torch.optim as optim
import torch.nn as nn
import torchvision.transforms as transforms
import copy


from tqdm import tqdm
from model.train.adv_train import pgd_attack, pgd_adaptive_step_size
from .loss_functions import get_train_loss, compute_diff



class SAM(torch.optim.Optimizer):   # 一个基于 Sharpness-Aware Minimization (SAM) 的优化器
    '''
    This part of code comes from "Sharpness-Aware Minimization for Efficiently Improving Generalization"
    @ARTICLE{2020arXiv201001412F,
        author = {{Foret}, Pierre and {Kleiner}, Ariel and {Mobahi}, Hossein and {Neyshabur}, Behnam},
            title = "{Sharpness-Aware Minimization for Efficiently Improving Generalization}",
            year = 2020,
            eid = {arXiv:2010.01412},
        eprint = {2010.01412},
    }
    '''
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

def list_avg(a_list):
    return sum(a_list) / len(a_list)

def get_weight_path(model,
                    module_type,    # 要读取的模块类型
                    file_path=None, # 直接使用file_path
                    epochs=None, # 训练的epochs，
                    save_path="aux_models_weight"
                    ):
    # 获取model的类名
    model_type = model.__class__.__name__

    # 读取权重路径的时候忽略这些操作符，兼容旧版本
    modes = [mode for mode in getattr(model,"mode","all").split("+") if mode not in ["all","raw","ws","svd_insert"]]
    modes = "+".join(modes)    

    if file_path is None:
        train_mode = getattr(model, "train_mode", "distill")
        if train_mode in ["PGD", "FGSM", "ATAS"]:  # 对抗训练，记录扰动预算
            run_name = f"{train_mode}_{model.adv_train_epsilon}"
        elif "diff" in train_mode:
            run_name = f"{train_mode}_{model.distillation_alpha}"
        else:
            run_name = train_mode
        filename = os.path.join(
            save_path,
            str(model_type),
            model.train_dataset,
            run_name,
            model.name.split("_")[0],
            model.layers_type,
            modes,
            str(model.feature_layer_idx),
            f"{module_type}.pth",
        )
        if epochs:
            dir_name, file_name = os.path.split(filename)
            filename = os.path.join(dir_name,"more",f"epoch {epochs}",file_name)  # 临时文件路径
    else:
        filename = file_path

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    return filename

def train_aux_model(aux_model,
                    train_modules,
                    train_module_parameters,
                    module_types,
                    train_dataloader,
                    val_dataloader,
                    teacher_model=None,
                    save_path = "aux_models_weight"):
    # 参数设置 
    batch_size = 25 # 模型训练的batch_size
    alpha = 0.2     # 蒸馏学习软标签权重
    aux_model_adv_train_epsilon = 0     # 对抗训练扰动预算，为0时关闭

    if "SASD" in module_types:  # 把all去掉，方便读写一致
        module_types = [f"SASD({teacher_model.train_mode})"]
    
    # 删除不需要保存组件的操作指令
    module_types = [module_type for module_type in module_types if module_type not in ["all","raw","ws","svd_insert"]]

    max_iter = 10000
    
    aux_train_mode = getattr(aux_model, "train_mode", "distill")
    print(f"辅助模型训练方法为：{aux_train_mode}")
    print(f"辅助模型训练batch_size为：{batch_size}")
    print(f"辅助模型训练数据为：{aux_model.train_dataset}")

    print(f"待训练模块为：{module_types}")
    print(f"待训练模块数量为：{len(train_modules)}")

    if getattr(aux_model,"train_mode","distill") in ["PGD","FGSM","ATAS"]:
        print(f"对抗训练扰动限制为：{aux_model_adv_train_epsilon}")

    if "diff" in getattr(aux_model,"train_mode","distill"):
        print(f"软标签权重为{alpha}")
    
    if isinstance(train_module_parameters[0]["params"],list):   # 设置device
        device = train_module_parameters[0]["params"][0].device
    else:
        device = next(train_module_parameters[0]["params"]).device

    if "SAM" in getattr(aux_model,"train_mode","distill"):
        if "sgd" in getattr(aux_model,"train_mode","distill"):
            learning_rate = 1e-4
            base_optimizer = torch.optim.SGD
            momentum = 0.9
            aux_optimizer = SAM(train_module_parameters, base_optimizer, lr=learning_rate, momentum=momentum)
        elif "adam" in getattr(aux_model,"train_mode","distill"):
            learning_rate = 1e-5
            base_optimizer = torch.optim.Adam
            aux_optimizer = SAM(train_module_parameters, base_optimizer, lr=learning_rate)
        else:
            assert 0
        
    else:   # 默认优化器参数
        if "resnet" in aux_model.name or "googlenet" in aux_model.name:
            learning_rate = 1e-5
        elif "vgg" in aux_model.name:
            learning_rate = 1e-5
        else:
            learning_rate = 1e-5
        aux_optimizer = optim.Adam(train_module_parameters, lr=learning_rate)


    print(f"辅助模型优化器为：{aux_optimizer}")

    augment = transforms.Compose([
        # 2) 几何变换
        transforms.RandomHorizontalFlip(p=0.5),   # 水平翻转
        transforms.RandomRotation(degrees=10),    # 轻微旋转，避免过强失真
        transforms.RandomApply([     # 3) 颜色空间增强（一般给自然场景图像用）
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
            )
        ], p=0.8),                                  # 不是每张都抖颜色，避免过拟合到奇怪颜色
        transforms.RandomGrayscale(p=0.2),  # 4) 随机灰度
        transforms.RandomErasing(   # 7) 随机擦除（Cutout 风格，作用在 Tensor 上，所以放在最后）
            p=0.5,
            scale=(0.02, 0.33),
            ratio=(0.3, 3.3),
            inplace=False,
        ),
    ])
    
    if not teacher_model:   # 如果没有定义教师模型，则默认设置为辅助模型对应的源模型
        teacher_model = aux_model.raw_model
    else:
        teacher_model = get_teacher_model(aux_model)
    print(f"教师模型信息为：name:{teacher_model.name} layer:{teacher_model.feature_layer_idx} mode:{teacher_model.mode} ")
    
    if aux_model.train_epochs is None:
        epochs = range(60) 
    else:
        train_epochs = aux_model.train_epochs
        if isinstance(train_epochs, float) and not train_epochs.is_integer():
            raise ValueError(f"辅助模型训练轮数必须是整数，当前值为 {train_epochs}")
        train_epochs = int(train_epochs)
        if train_epochs <= 0:
            raise ValueError(f"辅助模型训练轮数必须大于0，当前值为 {train_epochs}")
        epochs = range(train_epochs)
    for epoch in epochs:
        tqdm_train_dataloader = tqdm(train_dataloader)  # 训练初始化
        try:
            aux_model.train()
            teacher_model.eval()
            avg_success_rate = []
            for idx,(img,labels) in zip(range(max_iter),tqdm_train_dataloader):     
                # 加载训练图片
                with torch.no_grad():
                    iter_num = idx  # 迭代次数
                    img = img.to(device)
                                    
                    # 获取标签
                    try:
                        dataset_labels = torch.tensor([int(tqdm_train_dataloader.iterable.idx_to_class[label.item()]) for label in labels]).to(device)
                    except:
                        dataset_labels = None
                    logit_labels = teacher_model(img)
                    soft_labels = torch.nn.functional.softmax(logit_labels,dim=1)
                    hard_labels = torch.argmax(soft_labels,1)

                    # 数据增强
                    img = augment(img)  

                # 对抗训练
                if getattr(aux_model,"train_mode","distill") == "PGD":
                    adv_img = pgd_attack(aux_model, nn.CrossEntropyLoss(), img, hard_labels, aux_model_adv_train_epsilon, iter_num=2)
                elif getattr(aux_model,"train_mode","distill") == "FGSM":
                    adv_img = pgd_attack(aux_model, nn.CrossEntropyLoss(), img, hard_labels, aux_model_adv_train_epsilon, iter_num=1) # 在原始模型上生成对抗样本进行评估,返回归一化结果
                elif getattr(aux_model,"train_mode","distill") == "ATAS":
                    warmup_epochs = 5
                    if epoch < warmup_epochs:
                        adv_img = pgd_attack(aux_model, nn.CrossEntropyLoss(), img, hard_labels, aux_model_adv_train_epsilon, iter_num=2)
                    else:
                        adv_img, _ = pgd_adaptive_step_size(aux_model, img, hard_labels, 0, aux_model_adv_train_epsilon)
                else:
                    adv_img = img      
                
                outputs = aux_model(adv_img)    # 获取输出结果
                softmax_outputs = torch.nn.functional.softmax(outputs,dim=1)
                predict = torch.argmax(softmax_outputs,1)
                success_rate = ((predict == hard_labels).sum().item()/img.size(0)*100)
                avg_success_rate.append(success_rate)
                
                base_loss, diff_loss, loss = get_train_loss(aux_model,alpha,outputs,softmax_outputs,logit_labels,hard_labels,soft_labels)
                
                if "SAM" in getattr(aux_model,"train_mode","distill"):   # 更新梯度    
                    loss.backward()
                    aux_optimizer.first_step(zero_grad=True)    # 首次更新后重新计算损失
                    base_loss, diff_loss, loss = get_train_loss(aux_model,alpha,aux_model(adv_img),softmax_outputs,logit_labels,hard_labels,soft_labels)
                    loss.backward()
                    aux_optimizer.second_step(zero_grad=True)
                else:
                    aux_optimizer.zero_grad()
                    loss.backward()
                    # grad_norm = get_grad_norm(aux_model)
                    aux_optimizer.step()
                    
                if "diff" in getattr(aux_model,"train_mode","distill"):
                    tqdm_train_dataloader.set_description(f"loss:{loss:.4f} base:{base_loss:.4f} diff:{diff_loss:.4f} success:{success_rate:.2f}%")  
                else:
                    # tqdm_train_dataloader.set_description(f"loss:{loss:.4f} success:{success_rate:.2f}% grad_norm:{grad_norm:.4f} RelativeGrad: {get_relative_grad(aux_model):.4e} GradMean: {get_grad_mean(aux_model):.4e}")
                    tqdm_train_dataloader.set_description(f"loss:{loss:.4f} success:{success_rate:.2f}%")
        
            print(f"\nepoch {epoch+1} 训练集的平均成功率为:{list_avg(avg_success_rate):.2f}%")
            tem_filename = get_weight_path(aux_model,"Normalizer", epochs=epoch+1, save_path=save_path)   # 获取缓存路径
            with open(os.path.join(os.path.dirname(tem_filename),f"model_train_log"), 'a') as f:
                f.write(f'epoch {epoch+1} train acc: {list_avg(avg_success_rate):.2f}%\n')
    
        except:
            print(outputs)
            print(f"adv:{(adv_img).max():.4f} {(adv_img).min():.4f}")
            print(f"adv-img:{(adv_img-img).max():.4f} {(adv_img-img).min():.4f}") 
            print(f"img:{img.max():.4f} {img.min():.4f}")
            raise
        
        # 测试
        tqdm_val_dataloader = tqdm(val_dataloader)
        avg_success_rate = []
        aux_model.eval()
        with torch.no_grad():
            for idx,(img,_) in zip(range(10000),tqdm_val_dataloader):
                img = img.to(device)
                logit_labels = teacher_model(img)   # 获取辅助模型对应的原始模型输出
                soft_labels = torch.nn.functional.softmax(logit_labels,dim=1).detach()
                hard_labels = torch.argmax(soft_labels,1).detach() 
                outputs = aux_model(img)
                predicted = torch.argmax(outputs,1)
                success_rate = ((torch.argmax(outputs,1) == hard_labels).sum().item()/img.size(0)*100)
                avg_success_rate.append(success_rate)
                loss = compute_diff(outputs, hard_labels,"CE")
                tqdm_val_dataloader.set_description(f"loss:{loss:.4f} success:{success_rate:.2f}%")
        print(f"\nepoch {epoch+1} 验证集的平均成功率为:{list_avg(avg_success_rate):.2f}%")

        # 保存每个epoch的参数
        tem_filename = get_weight_path(aux_model,"Normalizer",epochs=epoch+1, save_path=save_path)   # 单独保存归一化层
        torch.save(aux_model.normalizer.state_dict(), tem_filename)
        for train_module,tem_module_type in zip(train_modules,module_types):    # 逐个组件保存
            if tem_module_type in ["all","raw","ws","svd_insert"]:
                continue
            tem_filename = get_weight_path(aux_model,tem_module_type,epochs=epoch+1, save_path=save_path)  # 临时文件路径
            if not os.path.exists(os.path.dirname(tem_filename)):
                os.makedirs(os.path.dirname(tem_filename))
            torch.save(train_module.state_dict(), tem_filename)
            print(f"保存{tem_module_type}到：{tem_filename}")
        with open(os.path.join(os.path.dirname(tem_filename),f"model_train_log"), 'a') as f:
            f.write(f'epoch {epoch+1} val acc: {list_avg(avg_success_rate):.2f}%\n')
    
    # 保存最终参数作为默认参数
    filename = get_weight_path(aux_model,"Normalizer", save_path=save_path)   # 单独保存归一化层
    torch.save(aux_model.normalizer.state_dict(), filename)
    for train_module,module_type in zip(train_modules,module_types):    # 逐个组件保存
        filename = get_weight_path(aux_model,module_type, save_path=save_path)
        if not os.path.exists(os.path.dirname(filename)):
            os.makedirs(os.path.dirname(filename))
        torch.save(train_module.state_dict(), filename)
        print(f"保存训练结果到：{filename}")
    
    # 保留训练信息
    with open(os.path.join(os.path.dirname(filename),f"model_train_log"), 'a') as f:
        f.write(f'Normalizer: {aux_model.normalizer}\n')
        f.write(f'all_epoch: {epochs}\n')
        f.write(f'model_name: {aux_model.name}\n')
        f.write(f'model_mode: {aux_model.mode}\n')
        f.write(f"train_mode: {aux_train_mode}\n")
        f.write(f'optmizer: {aux_optimizer}\n')
        f.write(f'avg_success: {list_avg(avg_success_rate):.2f}\n')


def load_weight(aux_model,
                module_types,
                train_dataloader=None,
                val_dataloader=None,
                save_path="aux_models_weight"
                ):    
    if isinstance(aux_model.parameters(),list):   # 设置device
        device = aux_model.parameters()[0].device
    else:
        device = aux_model.device

    train_module_parameters = []    # 设置需要训练的参数列表
    train_modules = []  # 设置需要训练的组件列表

    module_types_list = ["Normalizer","core_model"]  # 默认需要加载权重的组件名称列表
    module_types_list.extend(module_types.split("+"))   # 需要加载的辅助模型

    for module_type in module_types_list: # 逐个组件查询
        if module_type in ["all","raw","ws","svd_insert"]:    # 以下不需要加载权重(兼容旧版本)
            continue
        filename = get_weight_path(aux_model,module_type,epochs=getattr(aux_model, "train_epochs", 5), save_path=save_path) # 获取权重路径, 根据模型预设的训练轮次读取对应权重文件
        if os.path.isfile(filename): # 查找需要加载的权重，存在即加载
            print(f"正在加载：{filename}")
            if module_type in ["Normalizer"]:  # 归一化层加载参数
                aux_model.normalizer.load_state_dict(torch.load(filename, weights_only=False, map_location=device), strict=False)
                print(f"Normalizer加载成功，当前参数为: ")
                print(f"    {aux_model.normalizer}")
            elif module_type in ["core_model"]:  # 归一化层加载参数
                aux_model.model.load_state_dict(torch.load(filename, weights_only=False, map_location=device), strict=False)
            elif "classifier" in module_type:    # 辅助分类器加载参数 
                aux_model.new_classifier.load_state_dict(torch.load(filename, weights_only=False, map_location=device), strict=False)
            elif module_type in ["conv_skip","conv_insert","features_skip"]:  # 辅助卷积层加载参数
                aux_model.aux_conv.load_state_dict(torch.load(filename, weights_only=False, map_location=device), strict=False)  # 辅助卷积层加载参数
            else:
                raise ValueError(f"无效的模块类型：{module_type}")
        else:   # 不存在则训练
            print(f"未找到目标文件{filename}")
            if module_type == "Normalizer":   # 归一化层参数
                print(f"准备训练归一化层")
                print(f"{aux_model.normalizer}")
                aux_model.normalizer.requires_grad = True
                train_modules.append(aux_model.normalizer)
            if "core_model" in module_type:
                train_module_parameters.append({"params":aux_model.model.parameters()})  # 核心模型参数
                train_modules.append(aux_model.model)
                print(f"准备训练核心模型原始参数")
            if "classifier" in module_type:    # 辅助分类器参数
                train_module_parameters.append({"params":aux_model.new_classifier.parameters()})
                train_modules.append(aux_model.new_classifier)
                print(f"准备训练辅助分类器:{aux_model.new_classifier}")
            if module_type in ["conv_skip","conv_insert","features_skip"]:
                train_module_parameters.append({"params":aux_model.aux_conv.parameters()})  #辅助卷积层参数
                train_modules.append(aux_model.aux_conv)
                print(f"准备训练辅助卷积层:{aux_model.aux_conv}")
    
    if len(train_modules):
        if train_dataloader is None or val_dataloader is None:
            raise ValueError("需要训练辅助模型，但未提供训练或验证dataloader！")
        train_aux_model(aux_model = aux_model,
                        train_modules = train_modules,
                        train_module_parameters = train_module_parameters,
                        module_types = module_types_list,
                        train_dataloader = train_dataloader,
                        val_dataloader = val_dataloader,
                        )    # 直接训练那个参数
    else:
        print("所有权重加载完成！")
    return 0


def get_teacher_model(aux_model):
    from model.aux_model.VariableForwardModel import VariableForwardAuxModel
    print(f"正在读取教师模型的参数,模式为：{aux_model.teacher_mode},训练模式为：{aux_model.teacher_train_mode}")
    teacher_model = VariableForwardAuxModel(
                                model=aux_model.raw_model,
                                aux_model_mode=aux_model.teacher_mode,
                                aux_model_train_mode=aux_model.teacher_train_mode,
                                aux_model_teacher_mode=None,
                                aux_model_teacher_train_mode=None,
                                random_weights=False,
                                aux_model_prune_rate=aux_model.prune_rate,
                                aux_classes_num=aux_model.classes_num,
                                loss_weight=1,
                                layers_type=aux_model.layers_type,
                                device=aux_model.device)  # 创建辅助模型
    print(f"教师模型{teacher_model.name}创建完成, 正在加载参数。。。。。。")
    load_weight(teacher_model,teacher_model.mode)   # 为教师模型读取微调后的参数,不存在则训练
    return teacher_model.to(aux_model.device)

def SASD(args,aux_model):
    teacher_model = get_teacher_model(args,aux_model)
    student_model = aux_model  # 重命名一下，作为身份标识

    # 训练参数设置
    train_module_parameters = [{"params":student_model.aux_parameters}]
    train_modules = [(student_model)]
    module_types = "SASD"   # 要训练学生模型的所有参数
    student_model.train_mode = "SAM(adam)+distillation"  # 设置对学生模型进行平滑蒸馏
    train_aux_model(args,student_model,train_modules,train_module_parameters,module_types,teacher_model=teacher_model)
    return 0

def get_aux_parameters(model):
    return model.aux_parameters
