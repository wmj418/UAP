import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss import *
from strategy import *
debug = False

# def self_paced_scheduler(prior_type, complexity_state, feedback, max_samples=8):
#     """
#     自步课程调度器：根据学习反馈动态调整扰动复杂度，
#     样本数量直接由当前复杂度等级指定，不再动态变更。
#
#     Args:
#         prior_type (str): 扰动类型，可选 'gauss', 'jigsaw', 'perlin'
#         complexity_state (dict): 当前状态，应包含 {'index': int}
#         feedback (dict): 训练反馈，包括 'loss_delta', 'sat', 'loss_increase'
#         max_samples (int): 样本数上限（用于截断）
#
#     Returns:
#         dict: {'index': 新复杂度索引, 'value': 当前复杂度值, 'num_samples': 当前使用样本数}
#     """
#
#     # 各扰动类型复杂度等级定义：每项为 (复杂度值, 推荐样本数)
#     level_dict = {
#         'gauss': [(10, 1), (20, 1), (30, 1), (40, 1), (50, 2), (60, 2), (70, 4), (80, 4),
#                   (90, 8), (100, 8), (110, 8), (120, 8), (127, 8)],
#         'jigsaw': [(i, 1 if i < 8 else 2 if i < 12 else 4) for i in range(1, 30)],
#         'perlin': [(120, 1), (110, 1), (100, 1), (90, 1), (80, 2), (70, 2),
#                    (60, 4), (50, 4), (40, 8), (30, 8), (20, 8), (10, 8)]
#     }
#
#     # 获取当前扰动类型的等级列表
#     levels = level_dict.get(prior_type.lower())
#     if levels is None:
#         raise ValueError(f"Unsupported prior type: {prior_type}")
#
#     # 当前复杂度 index
#     idx = complexity_state.get('index', 0)
#
#     # === Step 1: 调整复杂度 ===
#     if feedback['loss_delta'] < 0.0005 and feedback['sat'] > 0.3:
#         idx = min(idx + 1, len(levels) - 1)
#     elif feedback['loss_increase']:
#         idx = max(idx - 1, 0)
#
#     # 当前等级：(复杂度值, 推荐样本数)
#     current_value, current_num = levels[idx]
#
#     # 样本数不超过 max_samples
#     num_samples = min(current_num, max_samples)
#
#     return {
#         'index': idx,
#         'value': current_value,
#         'num_samples': num_samples
#     }


# def self_paced_scheduler(prior_type, complexity_state, feedback, max_samples=8):
#     # 定义复杂度等级
#     if prior_type == 'gauss':
#         levels = [(10,1),(20,1),(30,1),(40,1),(50,2),(60,2),(70,4),(80,4),(90,8),(100,8),(110,8),(120,8), (127,8)]
#     elif prior_type == 'jigsaw':
#         levels = [(1,1),(2,1),(3,1),(4,1),(5,1),(6,1),(7,1),(8,2),(9,2),(10,2),(11,2),(12,4),(13,4), (14,4), (15,4), (16,4), (17,4), (18,4), (19,4), (20,4), (21,4), (22,4), (23,4), (24,4), (25,4), (26,4), (27,4), (28,4), (29,4)]
#     elif prior_type == 'perlin':
#         levels = [(120,1), (110,1), (100,1),(90,1),(80,2), (70,2), (60,4), (50,4), (40,8), (30,8), (20,8), (10,8)]
#
#     # 获取当前复杂度索引
#     idx = complexity_state.get('index', 0)
#
#     # Step 1: 更新扰动复杂度
#     if feedback['loss_delta'] < 0.0005 and feedback['sat'] > 0.3:
#         idx = min(idx + 1, len(levels) - 1)  # 学得好，提高复杂度
#     elif feedback['loss_increase']:
#         idx = max(idx - 1, 0)  # 学得差，降低复杂度
#
#     current_level = levels[idx]
#
#     # # Step 2: 自步选择样本数量（最多 max_samples）
#     # if feedback['loss_delta'] < 0.0005 and feedback['sat'] > 0.3:
#     #     num_samples = max_samples  # 表现好，全部用
#     # elif feedback['loss_increase']:
#     #     num_samples = max(1, max_samples // 2)  # 表现差，减少一半
#     # else:
#     #     num_samples = int(0.75 * max_samples)  # 中等
#
#     return {
#         'index': idx,             # 当前复杂度索引
#         'value': current_level,   # 当前扰动复杂度
#         'num_samples': current_level  # 当前使用的样本数
#     }
def self_paced_scheduler(prior_type, complexity_state, feedback,
                         patience_increase_thresh=10, cooldown_period=10):
    """
    自步课程学习调度器——“持续收敛则保持，性能变差才升复杂度”版本。

    参数：
        prior_type: str，先验类型（'gauss'、'jigsaw'、'perlin'）
        complexity_state: dict，上次的状态（{'index', 'patience_increase', 'cooldown'}）
        feedback: dict，反馈指标：
            - 'loss_delta' (float)：本轮 loss 相对于上轮的变化量
            - 'loss_increase' (bool)：本轮 loss 是否高于上轮
        patience_increase_thresh: int，累计多少次“loss 变差”才真正升复杂度
        cooldown_period: int，升完复杂度后需等待多少轮再做下一次判断

    返回：
        更新后的 complexity_state，其中包含：
        - 'prior_type'：当前先验类型
        - 'index'：当前复杂度等级索引
        - 'value'：当前复杂度参数与对应样本数 (tuple)
        - 'complexity_param'：单独的复杂度数值
        - 'num_samples'：当前使用的样本数
        - 'patience_increase'：已经累计多少次“loss 变差”
        - 'cooldown'：当前剩余冷却轮数
    """

    # 1. 各先验的复杂度等级表 (复杂度参数, 每轮样本数)
    levels = {
        'gauss': [
            (10, 1), (20, 1), (30, 1), (40, 1),
            (50, 2), (60, 2), (70, 4), (80, 4),
            (90, 8), (100, 8), (110, 8), (120, 8),
            (127, 8)
        ],
        'jigsaw': [
            (1, 1), (2, 1), (3, 1), (4, 1),
            (5, 1), (6, 1), (7, 1), (8, 2),
            (9, 2), (10, 2), (11, 2), (12, 4),
            (13, 4), (14, 4), (15, 4), (16, 4),
            (17, 4), (18, 4), (19, 4), (20, 4),
            (21, 4), (22, 4), (23, 4), (24, 4),
            (25, 4), (26, 4), (27, 4), (28, 4),
            (29, 4)
        ],
        'perlin': [
            (120, 1), (110, 1), (100, 1), (90, 1),
            (80, 2), (70, 2), (60, 4), (50, 4),
            (40, 8), (30, 8), (20, 8), (10, 8)
        ]
    }

    # 2. 如果传入的状态为空，则做一次初始化
    if complexity_state is None:
        complexity_state = {
            'index': 0,
            'patience_increase': 0,
            'cooldown': 0
        }

    # 当前复杂度等级索引
    idx = complexity_state.get('index', 0)
    # 累计检测到 loss 变差的次数
    patience_increase = complexity_state.get('patience_increase', 0)
    # 冷却期剩余轮数
    cooldown = complexity_state.get('cooldown', 0)

    # 取出当前先验的等级列表
    lv = levels[prior_type]

    # 3. 如果还在冷却期，直接跳过复杂度调整、冷却减一
    if cooldown > 0:
        complexity_state['cooldown'] = cooldown - 1

    else:
        # 4. 仅当“loss 变差”发生时，才累加 patience_increase
        if feedback['loss_increase']:
            patience_increase += 1
        else:
            # 如果本轮 loss 没有增大，则清零累积
            patience_increase = 0

        # 5. 当累计“loss 变差”次数达到阈值时，提升复杂度
        if patience_increase >= patience_increase_thresh:
            idx = min(idx + 1, len(lv) - 1)
            # 重置计数，进入冷却
            patience_increase = 0
            complexity_state['cooldown'] = cooldown_period

    # 6. 得到当前选中等级的 (参数值, 样本数)
    current_level = lv[idx]

    # 7. 返回更新后的状态
    return {
        'prior_type': prior_type,
        'index': idx,
        'value': current_level,             # (复杂度参数, 样本数)
        'complexity_param': current_level[0],
        'num_samples': current_level[1],
        'patience_increase': patience_increase,
        'cooldown': complexity_state.get('cooldown', 0)
    }



def psp_uap(model, args, device, prior=False):
    max_iter = 10000
    size = args.delta_size

    sat_threshold = 0.00001
    sat_prev = 0
    sat = 0
    sat_change = 0
    sat_min = 0.5
    sat_should_rescale = False
    num_copise = args.num_copies

    iter_since_last_fooling = 0
    iter_since_last_best = 0
    best_fooling_rate = 0

    xi_min = -args.epsilon
    xi_max = args.epsilon
    iter_num = 0
    max_angle = args.angle

    delta = (xi_min - xi_max) * torch.rand((1, 3, size, size), device=device) + xi_max
    delta.requires_grad = True

    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model, batch_size=args.batch_size)

    gauss_state = {'index': 0, 'value': 10,'num_samples':1}
    jigsaw_state = {'index': 0, 'value': 1,'num_samples':1}
    perlin_state = {'index': 0, 'value': 60,'num_samples':1}
    last_loss = None

    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        if prior != None:
            if prior == 'gauss':
                args.gauss_std = gauss_state['value']
                args.prior_batch = gauss_state['num_samples']
                random_batch = get_gauss_prior(args=args)
                print(f"[Iter {i}] Prior: Gaussian | std: {args.gauss_std}, samples: {args.prior_batch}")

            elif prior == 'jigsaw':
                args.jigsaw_n = jigsaw_state['value']
                args.prior_batch = jigsaw_state['num_samples']
                random_batch = get_jigsaw(delta, args, filter=True)
                print(f"[Iter {i}] Prior: Jigsaw | blocks: {args.jigsaw_n}, samples: {args.prior_batch}")

            elif prior == 'perlin':
                args.perlin_scale = perlin_state['value']
                args.prior_batch = perlin_state['num_samples']
                random_batch = get_perlin_prior(args=args)
                print(f"[Iter {i}] Prior: Perlin | scale: {args.perlin_scale}, samples: {args.prior_batch}")

            example_prior = delta + random_batch.to(device) if random_batch is not None else delta

        else:
            example_prior = delta
            print(f"[Iter {i}] No prior used")

        semantic_priors = example_prior.repeat(num_copise, 1, 1, 1).to(device)
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(
                semantic_priors[j].unsqueeze(0),
                prior=random_batch,
                scale_crop=(0.08, 1),
                ratio_crop=(3./4., 4./3.)
            ).squeeze(0)

        semantic_delta = semantic_priors.detach() + delta.repeat(num_copise * args.prior_batch, 1, 1, 1)
        semantic_priors_kd = semantic_priors.clone().detach()

        if args.input_transform:
            for j in range(semantic_delta.size(0)):
                prob = torch.rand(1)
                if prob.item() < 1/3:
                    semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior(
                        semantic_delta[j], semantic_priors_kd[j], args, random_batch, device=device)
                elif 1/3 <= prob.item() < 2/3:
                    semantic_delta[j], semantic_priors_kd[j] = scaling_transform(
                        semantic_delta[j], semantic_priors_kd[j], args, device=device)
                else:
                    semantic_delta[j], semantic_priors_kd[j] = shuffle_only(
                        semantic_delta[j], semantic_priors_kd[j], num_block=args.shuffle_block)

        model.zero_grad()
        if args.re_weight != True:
            loss = l2_layer_loss(model, semantic_delta, args, device)
        else:
            loss = l2_layer_loss_weight(model, semantic_delta, semantic_priors_kd, args, num_copise, device)
        loss.backward()

        optimizer.step()
        with torch.no_grad():
            delta.clamp_(xi_min, xi_max)

        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)

        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            print("\nGetting latest fooling rate...")
            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")
            # if prior == 'gauss':
            #     print(f"Current prior: GAUSS | std: {args.gauss_std}, num_samples: {args.prior_batch}")
            #     print(f"gauss_state: {gauss_state}")
            # elif prior == 'jigsaw':
            #     print(f"Current prior: JIGSAW | n: {args.jigsaw_n}, num_samples: {args.prior_batch}")
            #     print(f"jigsaw_state: {jigsaw_state}")
            # elif prior == 'perlin':
            #     print(f"Current prior: PERLIN | scale: {args.perlin_scale}, num_samples: {args.prior_batch}")
            #     print(f"perlin_state: {perlin_state}")
            # else:
            #     print("No prior used.")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta.clone().detach()
            else:
                iter_since_last_best += 1

            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            with torch.no_grad():
                delta.data = delta.data / 2 if iter_since_last_best < args.patience_interval - 1 else delta.data * 0.8
            sat_should_rescale = False

        if prior:
            feedback = {
                'loss_delta': last_loss - loss.item() if last_loss is not None else 0,
                'sat': sat,
                'loss_increase': loss.item() > last_loss if last_loss is not None else False
            }
            last_loss = loss.item()

            if prior == 'gauss':
                gauss_state = self_paced_scheduler('gauss', gauss_state, feedback)
            elif prior == 'jigsaw':
                jigsaw_state = self_paced_scheduler('jigsaw', jigsaw_state, feedback)
            elif prior == 'perlin':
                perlin_state = self_paced_scheduler('perlin', perlin_state, feedback)

    return best_uap