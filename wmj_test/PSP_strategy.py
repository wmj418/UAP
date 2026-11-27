def curriculum_strategy_gauss(iter_num, args):
    if iter_num == 1600 or iter_num == 2400 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2

    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std = args.std + args.gauss_gamma
    if args.std > 127:
        args.std = 127
    return args


def curriculum_strategy_jigsaw(iter_num, args):
    if iter_num == 1600 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2
    if iter_num < 1000:
        if iter_num % 200 == 0:
            args.fre += 1

    if iter_num >= 1000:
        if iter_num % 400 == 0:
            args.fre += 1

    return args
def curriculum_strategy_perlin(iter_num, args):
    """
    课程式策略：逐步调整 Perlin 噪声参数。
    - 增加 prior_batch
    - 减小 scale（即增大频率）
    """
    if iter_num in [1600, 2400, 3200]:
        args.prior_batch = args.prior_batch * 2
    if hasattr(args, 'perlin_scale'):
        if iter_num % args.gauss_t0 == 0 and args.perlin_scale > 10:
            args.perlin_scale -= args.gauss_gamma
        if args.perlin_scale < 10:
            args.perlin_scale = 10
    else:
        args.perlin_scale = 120  # 默认初始化
    return args

def curriculum_strategy_jigsaw_resnet152(iter_num, args):
    if iter_num == 1600 or iter_num == 3200:
        args.prior_batch = args.prior_batch * 2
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

    if iter_num > 1200 and iter_num <= 3000:

        if iter_num % 600 == 0:
            args.fre += 1

    return args