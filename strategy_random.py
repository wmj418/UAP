def curriculum_strategy_gauss(iter_num, args):
    if iter_num == 2400:
        args.prior_batch = args.prior_batch * 2
    if iter_num % args.gauss_t0 == 0 and args.std < 127:
        args.std = args.std + args.gauss_gamma
    if args.std > 127:
        args.std = 127
    return args
def curriculum_strategy_perlin(iter_num, args):
    if iter_num == 2400:
        args.prior_batch = args.prior_batch * 2
    if hasattr(args, 'perlin_scale'):
        if iter_num % args.gauss_t0 == 0 and args.perlin_scale > 10:
            args.perlin_scale -= args.gauss_gamma
        if args.perlin_scale < 10:
            args.perlin_scale = 10
    else:
        args.perlin_scale = 120  # 默认初始化
    return args

def curriculum_strategy_jigsaw(iter_num,args):
    if iter_num == 2400:
        args.prior_batch = args.prior_batch * 2
    if iter_num < 1000:
        if iter_num % 200 == 0:
            args.fre += 1

    if iter_num >= 1000:
        if iter_num % 400 == 0:
            args.fre += 1
    return args
