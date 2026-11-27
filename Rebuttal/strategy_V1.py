def curriculum_strategy_gauss(iter_num, args):
    """
    课程式策略：逐步调整 Gaussian 噪声参数。
    - 增加 prior_batch
    - 增大 std
    """
    model = getattr(args, "model_name", "").lower()

    # prior_batch 翻倍逻辑
    if "resnet152" in model:
        if iter_num in [1600, 3200]:
            args.prior_batch *= 2
    else:
        if iter_num in [1600, 2400, 3200]:
            args.prior_batch *= 2

    # std 更新逻辑
    if iter_num % getattr(args, 'gauss_t0', 100) == 0 and getattr(args, 'std', 0) < 127:
        args.std = getattr(args, 'std', 0) + getattr(args, 'gauss_gamma', 5)
    if getattr(args, 'std', 0) > 127:
        args.std = 127

    return args

def curriculum_strategy_perlin(iter_num, args):
    """
    课程式策略：逐步调整 Perlin 噪声参数。
    - 增加 prior_batch
    - 减小 scale（即增大频率）
    """
    model = getattr(args, "model_name", "").lower()
    # prior_batch 翻倍逻辑
    if "resnet152" in model:
        if iter_num in [1600, 3200]:
            args.prior_batch *= 2
    else:
        if iter_num in [1600, 2400, 3200]:
            args.prior_batch *= 2

    # Perlin scale 更新逻辑
    if not hasattr(args, 'perlin_scale'):
        args.perlin_scale = 120  # 默认初始化

    if hasattr(args, 'perlin_scale'):
        if iter_num % getattr(args, 'gauss_t0', 100) == 0 and args.perlin_scale > 10:
            args.perlin_scale -= getattr(args, 'gauss_gamma', 5)
        if args.perlin_scale < 10:
            args.perlin_scale = 10
    return args



def curriculum_strategy_jigsaw(iter_num, args):
    """
    自步学习策略 (Jigsaw prior)
    根据迭代次数动态调整 prior_batch 和 fre 参数。
    同时兼容 GoogLeNet、ResNet 与其他模型。
    """

    model = getattr(args, "model_name", "").lower()

    if model == "googlenet":
        # GoogLeNet 的 curriculum 策略
        if iter_num in [1600, 2400, 3200]:
            args.prior_batch *= 2
        if iter_num <= 1200:
            if iter_num % 400 == 0:
                args.fre += 1
        if iter_num > 1200:  # and iter_num <= 3000:

            if iter_num % 600 == 0:
                args.fre += 1

    else:
        # 默认策略（VGG, ResNet 等）
        if "resnet" in model:
            # ResNet: 在 1600 和 3200 时翻倍
            if iter_num in [1600, 3200]:
                args.prior_batch *= 2
        else:
            # 其他模型（比如 VGG）: 在 1600, 2400, 3200 翻倍
            if iter_num in [1600, 2400, 3200]:
                args.prior_batch *= 2

        # fre 调整规则（VGG/ResNet 共用）
        if iter_num < 1000 and iter_num % 200 == 0 and iter_num > 0:
            args.fre += 1
        elif iter_num >= 1000 and iter_num % 400 == 0:
            args.fre += 1

    return args

def curriculum_strategy_voronoi_jigsaw(iter_num, args):
    """
    自步学习策略 (Jigsaw prior)
    根据迭代次数动态调整 prior_batch 和 fre 参数。
    同时兼容 GoogLeNet、ResNet 与其他模型。
    """

    model = getattr(args, "model_name", "").lower()

    if model == "googlenet":
        # GoogLeNet 的 curriculum 策略
        if iter_num in [1600, 2400, 3200]:
            args.prior_batch *= 2
        if iter_num <= 1200:
            if iter_num % 400 == 0:
                args.fre += 1
        if iter_num > 1200:  # and iter_num <= 3000:

            if iter_num % 600 == 0:
                args.fre += 1

    else:
        # 默认策略（VGG, ResNet 等）
        if "resnet" in model:
            # ResNet: 在 1600 和 3200 时翻倍
            if iter_num in [1600, 3200]:
                args.prior_batch *= 2
        else:
            # 其他模型（比如 VGG）: 在 1600, 2400, 3200 翻倍
            if iter_num in [1600, 2400, 3200]:
                args.prior_batch *= 2

        # fre 调整规则（VGG/ResNet 共用）
        if iter_num < 1000 and iter_num % 200 == 0 and iter_num > 0:
            args.fre += 1
        elif iter_num >= 1000 and iter_num % 400 == 0:
            args.fre += 1

    return args



def curriculum_strategy_hybrid(iter_num,args):
    if args.prior == 'gauss':
        if iter_num == 1600 or iter_num == 2400 or iter_num == 3200:
            args.prior_batch = args.prior_batch * 2

        if iter_num % args.gauss_t0 == 0 and args.std < 127:
            args.std = args.std + args.gauss_gamma
        if args.std > 127:
            args.std = 127
        if iter_num >= 1000:
            if iter_num % 400 == 0:
                args.fre += 1

    if args.prior == 'jigsaw':
        if iter_num == 1600 or iter_num==3200:
            args.prior_batch = args.prior_batch*2
        if iter_num < 1000:
            if iter_num % 200 == 0:
                args.fre += 1

        if iter_num >= 1000:
            if iter_num % 400 == 0:
                args.fre += 1

    return args
def curriculum_strategy_jigsaw_resnet152(iter_num,args):
    # if iter_num == 1600 or iter_num==3200:
    #     args.prior_batch = args.prior_batch*2
    if iter_num < 1000:
        if iter_num % 200 == 0:
            args.fre += 1

    if iter_num >= 1000:
        if iter_num % 400 == 0:
            args.fre += 1

    return args


def curriculum_strategy_jigsaw_googlenet(iter_num, args):
    if iter_num == 1600 or iter_num == 2400 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2

    if iter_num <= 1200:
        if iter_num % 400 == 0:
            args.fre += 1

    if iter_num > 1200:  # and iter_num <= 3000:

        if iter_num % 600 == 0:
            args.fre += 1

    return args





