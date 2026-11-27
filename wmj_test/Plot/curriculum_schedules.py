"""Persistent curriculum schedules for synthetic image priors.

Difficulty convention:
- Gaussian becomes harder as ``std`` increases.
- Perlin becomes harder as ``perlin_scale`` decreases.
- Jigsaw/Voronoi-Jigsaw becomes harder as ``fre`` increases.

Iteration zero preserves the configured initial difficulty. Schedule updates are
applied at later milestones and mutate a persistent namespace in place.
"""


def _validate_schedule_args(args):
    if args.prior_batch < 1:
        raise ValueError("prior_batch must be at least 1")
    if args.gauss_t0 <= 0:
        raise ValueError("gauss_t0 must be positive")
    if args.gauss_gamma <= 0:
        raise ValueError("gauss_gamma must be positive")


def _maybe_double_batch(iter_num, args, enabled):
    if enabled and iter_num == 2400:
        args.prior_batch *= 2


def _update_gauss(iter_num, args, double_batch):
    _validate_schedule_args(args)
    _maybe_double_batch(iter_num, args, double_batch)
    if iter_num > 0 and iter_num % args.gauss_t0 == 0:
        args.std = min(args.std + args.gauss_gamma, 127)
    return args


def _update_perlin(iter_num, args, double_batch):
    _validate_schedule_args(args)
    _maybe_double_batch(iter_num, args, double_batch)
    if not hasattr(args, "perlin_scale"):
        args.perlin_scale = 120
    elif iter_num > 0 and iter_num % args.gauss_t0 == 0:
        args.perlin_scale = max(args.perlin_scale - args.gauss_gamma, 10)
    return args


def _update_jigsaw(iter_num, args, double_batch):
    _validate_schedule_args(args)
    _maybe_double_batch(iter_num, args, double_batch)
    interval = 200 if iter_num < 1000 else 400
    if iter_num > 0 and iter_num % interval == 0:
        args.fre += 1
    return args


def curriculum_strategy_gauss(iter_num, args):
    return _update_gauss(iter_num, args, double_batch=True)


def curriculum_strategy_perlin(iter_num, args):
    return _update_perlin(iter_num, args, double_batch=True)


def curriculum_strategy_jigsaw(iter_num, args):
    return _update_jigsaw(iter_num, args, double_batch=True)


def curriculum_strategy_voronoi_jigsaw(iter_num, args):
    return _update_jigsaw(iter_num, args, double_batch=True)


def curriculum_strategy_gauss_resnet152(iter_num, args):
    return _update_gauss(iter_num, args, double_batch=False)


def curriculum_strategy_perlin_resnet152(iter_num, args):
    return _update_perlin(iter_num, args, double_batch=False)


def curriculum_strategy_jigsaw_resnet152(iter_num, args):
    return _update_jigsaw(iter_num, args, double_batch=False)


def curriculum_strategy_gauss_vit(iter_num, args):
    return _update_gauss(iter_num, args, double_batch=False)


def curriculum_strategy_perlin_vit(iter_num, args):
    return _update_perlin(iter_num, args, double_batch=False)


def curriculum_strategy_jigsaw_vit(iter_num, args):
    return _update_jigsaw(iter_num, args, double_batch=False)


def get_curriculum_strategies(model_family):
    """Return Gauss, Jigsaw and Perlin schedules for a model family."""
    normalized = model_family.lower().replace("-", "").replace("_", "")
    if normalized == "resnet152":
        return (
            curriculum_strategy_gauss_resnet152,
            curriculum_strategy_jigsaw_resnet152,
            curriculum_strategy_perlin_resnet152,
        )
    if normalized in {"vit", "visiontransformer"}:
        return (
            curriculum_strategy_gauss_vit,
            curriculum_strategy_jigsaw_vit,
            curriculum_strategy_perlin_vit,
        )
    return (
        curriculum_strategy_gauss,
        curriculum_strategy_jigsaw,
        curriculum_strategy_perlin,
    )
