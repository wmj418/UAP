import os


best_truncated_args = {
    "alexnet": (1.0, 0.2, 1.0, ["gauss", 10, 400, 10]),
    "vgg16": (0.8, 0.7, 1.0, ["gauss", 10, 400, 2]),
    "vgg19": (0.8, 0.8, 0.5, ["gauss", 10, 400, 10]),
    "resnet152": (0.3, 0.2, 1.5, ["jigsaw", 600, 1, 4200]),
    "googlenet": (0.6, 0.7, 1.3, ["jigsaw", 600, 1, 4200]),
}

best_data_type = {
    "alexnet": "jigsaw",
    "vgg16": "jigsaw",
    "vgg19": "jigsaw",
    "resnet152": "jigsaw",
    "googlenet": "jigsaw",
    "vit_base_patch16_224": "jigsaw",
    "deit_base_patch16_224": "jigsaw",
}

best_truncate_layer_rate = {
    "alexnet": 0.9,
    "vgg16": 1,
    "vgg19": 0.9,
    "resnet152": 0.6,
    "googlenet": 0.3,
    "vit_base_patch16_224": 0.6,
    "deit_base_patch16_224": 0.7,
}

best_aux_model_rate = {
    "alexnet": 0.3,
    "vgg16": 0.8,
    "vgg19": 1,
    "resnet152": 0.8,
    "googlenet": 0.9,
    "vit_base_patch16_224": 0.6,
    "deit_base_patch16_224": 0.8,
}


def safe_get(args, name, default=None):
    return getattr(args, name, default)


def set_best_args(args):
    if not safe_get(args, "auto_set", False):
        return args

    loss_function = safe_get(args, "loss_function", "")
    train_dataset_name = safe_get(args, "train_dataset_name")

    if "untarget_cos" in loss_function:
        if train_dataset_name != "jigsaw":
            print("\n建议使用 jigsaw 数据集进行训练，效果更稳定。")
        else:
            args.max_iter = 1000
            args.prior_batch = 20
            args.curriculum_strategy = False
            args.jigsaw_filter = True
            args.fre = "random"
            args.jigsaw_t0 = 200
            args.jigsaw_gamma = 1

        args.sat_update = False
        args.uap_lr = 0.1

    elif "MDM" in loss_function:
        print("正在自动设置AE-UAP最优参数!")
        args.max_iter = 10000
        args.sat_update = True
        args.curriculum_strategy = True

        if train_dataset_name != "jigsaw":
            print("\n建议使用 jigsaw 数据集进行训练，效果更稳定。")
        if train_dataset_name == "jigsaw":
            args.prior_batch = 1
            args.jigsaw_filter = True
            args.fre = 15
            args.jigsaw_t0 = 600
            args.jigsaw_gamma = 1
            args.jigsaw_end_iter = 4200
        elif train_dataset_name == "gauss":
            args.prior_batch = 1
            args.std = 50
            args.gauss_t0 = 4200
            args.gauss_gamma = 10

        if safe_get(args, "auto_set_truncate", False):
            truncate_rates = []
            for model_name in safe_get(args, "surrogate_model", "").split(","):
                if model_name in best_truncate_layer_rate:
                    truncate_rates.append(str(best_truncate_layer_rate[model_name]))
                else:
                    print(f"{model_name} 没有预设的最优截断率，回退到 1。")
                    truncate_rates.append("1")
            args.truncate_layer_rate = ",".join(truncate_rates)

        if safe_get(args, "auto_set_prune", False):
            prune_rates = []
            for model_name in safe_get(args, "surrogate_model", "").split(","):
                if model_name in best_aux_model_rate:
                    prune_rates.append(str(best_aux_model_rate[model_name]))
                else:
                    print(f"{model_name} 没有预设的最优裁剪率，回退到 1。")
                    prune_rates.append("1")
            args.aux_model_prune_rate = ",".join(prune_rates)

        if safe_get(args, "self_ensemble_mode") == "SPS":
            vit_keywords = ["deit", "hierarchical", "ensemble", "T2t", "swin", "vit", "tnt"]
            cnn_keywords = ["alexnet","vgg","resnet","inception","googlenet","densenet"]
            if any(keyword in model_name for model_name in safe_get(args, "surrogate_model", "").split(",") for keyword in vit_keywords):
                args.aux_model_mode = "classifier"
            elif any(keyword in model_name for model_name in safe_get(args, "surrogate_model", "").split(",") for keyword in cnn_keywords):
                args.aux_model_mode = "feature_skip+classifier"
            else:
                pass
    if "SASD" in safe_get(args, "aux_model_mode", "") and hasattr(args, "SASD_train_mode"):
        args.aux_model_train_mode = safe_get(args, "SASD_train_mode")

    return args


def check_args(args):
    args.append_model_name = None

    dataset_pairs = [
        ("train_dataset_name", "train_dataset_path"),
        ("aux_train_dataset_name", "aux_train_dataset_path"),
        ("val_dataset_name", "val_dataset_path"),
        ("test_dataset_name", "test_dataset_path"),
    ]

    for dataset_name_attr, dataset_path_attr in dataset_pairs:
        dataset_name = safe_get(args, dataset_name_attr)
        current_path = safe_get(args, dataset_path_attr)

        if dataset_name in args.load_datasets:
            if "Generation" in dataset_name:
                auto_path = os.path.join(args.load_datasets[dataset_name], safe_get(args, "surrogate_model", ""))
            else:
                auto_path = args.load_datasets[dataset_name]
            setattr(args, dataset_path_attr, current_path or auto_path)
        elif not hasattr(args, dataset_path_attr):
            setattr(args, dataset_path_attr, None)
        else:
            pass

    if isinstance(safe_get(args, "target_model"), str):
        args.target_model = args.target_model.split(",")

    if safe_get(args, "aux_loss_function") == "auto" and hasattr(args, "loss_function"):
        args.aux_loss_function = args.loss_function

    return args


def print_args(args):
    print(f"随机种子为：{safe_get(args, 'seed')}")
    print(f"UAP 的扰动强度限制：{safe_get(args, 'epsilon')}")
    print(f"源模型为：{safe_get(args, 'surrogate_model')}")
    print(f"攻击的目标模型为：{safe_get(args, 'target_model')}")
    print(f"UAP 优化学习率为：{safe_get(args, 'uap_lr')}")

    loss_function = safe_get(args, "loss_function", "")
    print(f"使用的损失函数为：{loss_function}")
    if "diff" in loss_function:
        print(f"    差异计算方式为：{safe_get(args, 'diff_type')}")
    if "layer" in loss_function:
        print(f"    是否对非目标层最小化：{safe_get(args, 'layer_min')}")
        print(f"    是否反向取层：{safe_get(args, 'layer_reverse')}")
        print(f"    参与计算损失的层比例为：{safe_get(args, 'truncate_layer_rate')}")

    train_dataset_name = safe_get(args, "train_dataset_name")
    print(f"训练图像为：{train_dataset_name}")
    print(f"训练图像batch_size为{args.prior_batch}")
    if train_dataset_name:
        print(f"训练图像的 batch_size 为：{safe_get(args, 'prior_batch')}")
        train_dataset_path = safe_get(args, "train_dataset_path")
        if train_dataset_path:
            print(f"    训练数据集路径：{train_dataset_path}")
        else:
            print(f"    是否开启课程学习：{safe_get(args, 'curriculum_strategy')}")
            if train_dataset_name == "jigsaw":
                print(f"    拼图图像是否滤波：{safe_get(args, 'jigsaw_filter')}")
                print(f"    拼图图像频率：{safe_get(args, 'fre')}")
                if safe_get(args, "curriculum_strategy"):
                    print(f"    拼图频率增长阈值：{safe_get(args, 'jigsaw_t0')}")
                    print(f"    拼图频率增长步长：{safe_get(args, 'jigsaw_gamma')}")
                    print(f"    停止增加频率的迭代次数：{safe_get(args, 'jigsaw_end_iter')}")
            elif train_dataset_name == "gauss":
                print(f"    高斯噪声标准差：{safe_get(args, 'std')}")
                if safe_get(args, "curriculum_strategy"):
                    print(f"    高斯标准差增长阈值：{safe_get(args, 'gauss_t0')}")
                    print(f"    高斯标准差增长步长：{safe_get(args, 'gauss_gamma')}")

    print(f"验证数据集路径：{safe_get(args, 'val_dataset_path')}")
    print(f"测试数据集路径：{safe_get(args, 'test_dataset_path')}")
    print(f"饱和率修正状态为：{safe_get(args, 'sat_update')}")

    self_ensemble_mode = safe_get(args, "self_ensemble_mode")
    print(f"自集成增强模式为：{self_ensemble_mode}")
    if self_ensemble_mode == "SPS":
        print(f"    辅助模型数量为：{safe_get(args, 'aux_model_num')}")
        print(f"    辅助模型路径为：{safe_get(args, 'aux_checkpoints_path')}")
        print(f"    辅助模型模式为：{safe_get(args, 'aux_model_mode')}")
        if "classifier" in safe_get(args, "aux_model_mode", ""):
            print(f"    辅助分类器输出类别数：{safe_get(args, 'aux_model_classes_num')}")
        print(f"    辅助模型损失函数为：{safe_get(args, 'aux_loss_function')}")
        print(f"    是否使用随机辅助模型权重：{safe_get(args, 'aux_model_random_weights')}")
        print(f"    辅助模型训练方式为：{safe_get(args, 'aux_model_train_mode')}")
        print(f"    辅助模型训练数据为：{safe_get(args, 'aux_train_dataset_name')}")
        print(f"    辅助模型训练轮次为：{safe_get(args, 'aux_train_epochs')}")
        if any(item in safe_get(args, "aux_model_train_mode", "").split(",") for item in ["PGD", "FGSM", "ATAS"]):
            print(f"    对抗训练扰动限制为：{safe_get(args, 'aux_model_adv_train_epsilon')}")
        print(f"    辅助模型归一化模式为：{safe_get(args, 'Normalizer_mode')}")
        print(f"    辅助模型裁剪率为：{safe_get(args, 'aux_model_prune_rate')}")
        print(f"    辅助模型层类型为：{safe_get(args, 'aux_model_layer_type')}")
        print(f"    集成辅助模型损失权重为：{safe_get(args, 'aux_loss_weight')}")
        print(f"    集成计算方式为：{safe_get(args, 'loss_ensemble_mode')}")


def get_aux_args(args, i):
    idx = i
    if args is None:
        return None
    if isinstance(args, str):
        arg_list = args.split(",")
    elif isinstance(args, (int, float, bool)):
        arg_list = [args]
    else:
        raise ValueError("输入参数类型错误！")
    while idx >= len(arg_list) and idx > 0:
        idx -= 1
    return arg_list[idx]
