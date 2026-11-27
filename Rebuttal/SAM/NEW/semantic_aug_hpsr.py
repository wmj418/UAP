# import torch.nn.functional as F
# import torchvision.transforms.functional as TF
# from functions import *
# import random
#
#
# def truncated_normal(mean=0.0, std=1, low=-2, high=2):
#     while True:
#         val = torch.normal(mean=float(mean), std=float(std), size=(1,))
#         if low <= val <= high:
#             return float(val)
#
#
# def rotate_fill_prior(delta, semantic_kd, args, random_batch, device='cpu',
#                       interpolation=transforms.InterpolationMode.BILINEAR):
#     ori = delta.clone().to(device)
#     ori_kd = semantic_kd.clone().to(device)
#     angle = truncated_normal(mean=0.0, std=args.angle, low=-args.angle, high=args.angle)
#     # for delta rotate
#     rotated_delta = TF.rotate(delta, angle, fill=0, interpolation=interpolation)
#     mask = (rotated_delta == 0).float()
#     final_delta = rotated_delta * (1 - mask) + ori.to(device) * mask
#
#     # for semantic sample rotate
#     rotated_kd = TF.rotate(semantic_kd, angle, fill=0, interpolation=interpolation)
#     mask = (rotated_kd == 0).float()
#     final_kd = rotated_kd * (1 - mask) + ori_kd.to(device) * mask
#
#     return final_delta, final_kd
#
#
# def scaling_transform(delta, semantic_kd, args, device):
#     ratio = torch.empty(1).to(device)
#     ratio = ratio.uniform_(args.scale_t_low, args.scale_t_high).item()
#     final_delta = delta * ratio
#     final_kd = semantic_kd * ratio
#     return final_delta, final_kd
#
#
# def get_length(length, num_block):
#     length = int(length)
#     rand = np.random.uniform(size=num_block)
#     rand_norm = np.round(rand * length / rand.sum()).astype(np.int32)
#     rand_norm[rand_norm < 1] = 1
#     rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
#     return tuple(rand_norm)
#
#
# def shuffle_only(x, semantic_kd, num_block):
#     _, h, w = x.shape
#     width_length, height_length = get_length(w, num_block=num_block), get_length(h, num_block=num_block)
#     width_perm = np.random.permutation(np.arange(num_block))
#     height_perm = np.random.permutation(np.arange(num_block))
#
#     x_split_w = torch.split(x, width_length, dim=2)
#     x_split_h_l = [torch.split(x_split_w[i], height_length, dim=1) for i in width_perm]
#
#     shuffled_strips = []
#
#     for strip in x_split_h_l:
#         shuffled_height_sections = [strip[i] for i in height_perm]
#         shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
#         shuffled_strips.append(shuffled_strip)
#     x_h_perm = torch.cat(shuffled_strips, dim=2)
#
#     kd_split_w = torch.split(semantic_kd, width_length, dim=2)
#     kd_split_h_l = [torch.split(kd_split_w[i], height_length, dim=1) for i in width_perm]
#
#     shuffled_strips = []
#
#     for strip in kd_split_h_l:
#         shuffled_height_sections = [strip[i] for i in height_perm]
#         shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
#         shuffled_strips.append(shuffled_strip)
#     kd_h_perm = torch.cat(shuffled_strips, dim=2)
#
#     return x_h_perm, kd_h_perm
#
# def shear_transform(
#     delta, semantic_kd, args, device='cpu',
#     interpolation=transforms.InterpolationMode.BILINEAR,
#     eps=1e-6
# ):
#     """
#     对 delta 和 semantic_kd 同时做错切（Shear）变换，并用原图补回填充空洞。
#     兼容 [C,H,W] 与 [B,C,H,W]；shear 角度单位为“度”。
#     """
#     # 随机方向
#     sign_x = 1 if torch.rand(1) < 0.5 else -1
#     sign_y = 1 if torch.rand(1) < 0.5 else -1
#     args.shear = 1
#
#     # 控制幅度分布
#     magnitude_x = abs(truncated_normal(mean=0.0, std=args.shear/5, low=-args.shear, high=args.shear))
#     magnitude_y = abs(truncated_normal(mean=0.0, std=args.shear/5, low=-args.shear, high=args.shear))
#
#     shear_x = sign_x * magnitude_x
#     shear_y = sign_y * magnitude_y
#
#     # 备份原图（确保复制，不影响梯度图）
#     ori = delta.clone()
#     ori_kd = semantic_kd.clone()
#
#     def _affine_same_shear(x):
#         # 兼容 [C,H,W] 与 [B,C,H,W]
#         if x.dim() == 3:  # [C,H,W]
#             return TF.affine(
#                 x, angle=0, translate=(0, 0), scale=1.0,
#                 shear=(shear_x, shear_y), interpolation=interpolation, fill=0
#             )
#         elif x.dim() == 4:  # [B,C,H,W]
#             outs = []
#             for i in range(x.size(0)):
#                 outs.append(TF.affine(
#                     x[i], angle=0, translate=(0, 0), scale=1.0,
#                     shear=(shear_x, shear_y), interpolation=interpolation, fill=0
#                 ))
#             return torch.stack(outs, dim=0)
#         else:
#             raise ValueError(f"Unsupported tensor shape: {x.shape}")
#
#     # 执行几何变换
#     sheared_delta = _affine_same_shear(delta)
#     sheared_kd = _affine_same_shear(semantic_kd)
#
#     # 生成“空洞”mask（更稳：近似零判断）
#     mask_delta = (sheared_delta.abs() < eps).to(sheared_delta.dtype)
#     mask_kd = (sheared_kd.abs() < eps).to(sheared_kd.dtype)
#
#     # ✅ 用 clone() 避免 inplace 计算图冲突
#     final_delta = sheared_delta * (1.0 - mask_delta) + ori.clone() * mask_delta
#     final_kd=sheared_kd * (1.0 - mask_kd) + ori_kd.clone() * mask_kd
#
#     return final_delta.to(device), final_kd.to(device)
#
#
# def random_crop(X, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
#     C, H, W = X.shape
#     image_area = H * W
#
#     for attempt in range(10):
#         target_scale = random.uniform(scale[0], scale[1])
#         target_ratio = random.uniform(ratio[0], ratio[1])
#
#         target_area = image_area * target_scale
#         target_width = int(round(math.sqrt(target_area * target_ratio)))
#         target_height = int(round(math.sqrt(target_area / target_ratio)))
#
#         if target_height <= H and target_width <= W:
#             top = random.randint(0, H - target_height)
#             left = random.randint(0, W - target_width)
#             crop_x = X[:, top:top + target_height, left:left + target_width]
#             return crop_x, target_height, target_width, top, left
#
#     in_ratio = float(W) / float(H)
#     if in_ratio < min(ratio):
#         target_width = W
#         target_height = int(round(W / min(ratio)))
#     elif in_ratio > max(ratio):
#         target_height = H
#         target_width = int(round(H * max(ratio)))
#     else:
#         target_height = H
#         target_width = W
#
#     target_height = min(target_height, H)
#     target_width = min(target_width, W)
#
#     top = (H - target_height) // 2
#     left = (W - target_width) // 2
#     crop_x = X[:, top:top + target_height, left:left + target_width]
#     return crop_x, target_height, target_width, top, left
#
#
# def random_crop_and_resize(
#         X,
#         prior,
#         scale_crop=(0.2, 1.0),
#         ratio_crop=(3. / 4., 4. / 3.),
# ):
#     B, C, H, W = X.shape
#     original_size = (H, W)
#     resized_images = []
#
#     for i in range(B):
#         image = X[i]
#         crop_x, crop_h, crop_w, crop_top, crop_left = random_crop(
#             image, scale=scale_crop, ratio=ratio_crop
#         )
#         resized_crop_x = transforms.Resize(original_size)(crop_x.unsqueeze(0)).squeeze(0)
#         resized_images.append(resized_crop_x)
#
#     resized_images = torch.stack(resized_images)
#
#     return resized_images
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from functions_HPSR import *
import random


def truncated_normal(mean=0.0, std=1.0, low=-2.0, high=2.0):
    while True:
        val = torch.normal(mean=torch.tensor(float(mean)), std=torch.tensor(float(std)))
        val_item = val.item()
        if low <= val_item <= high:
            return val_item


def translate_prior(delta, semantic_kd, max_shift, device='cpu'):
    tx = np.random.randint(-max_shift, max_shift + 1)
    ty = np.random.randint(-max_shift, max_shift + 1)
    delta_shifted = TF.affine(delta, angle=0, translate=(tx, ty), scale=1, shear=0, fill=0)
    semantic_kd_shifted = TF.affine(semantic_kd, angle=0, translate=(tx, ty), scale=1, shear=0, fill=0)
    return delta_shifted.to(device), semantic_kd_shifted.to(device)


def rotate_fill_prior(delta, semantic_kd, perturbed, args, random_batch, device='cpu',
                      interpolation=transforms.InterpolationMode.BILINEAR):
    ori = delta.clone().to(device)
    ori_kd = semantic_kd.clone().to(device)
    ori_perturbed = perturbed.clone().to(device)

    angle = truncated_normal(mean=0.0, std=args.angle, low=-args.angle, high=args.angle)
    # for delta rotate
    rotated_delta = TF.rotate(delta, angle, fill=0, interpolation=interpolation)
    mask = (rotated_delta == 0).float()
    final_delta = rotated_delta * (1 - mask) + ori.to(device) * mask

    # for semantic sample rotate
    rotated_kd = TF.rotate(semantic_kd, angle, fill=0, interpolation=interpolation)
    mask = (rotated_kd == 0).float()
    final_kd = rotated_kd * (1 - mask) + ori_kd.to(device) * mask

    rotated_perturbed = TF.rotate(perturbed, angle, fill=0, interpolation=interpolation)
    mask = (rotated_perturbed == 0).float()
    final_perturbed = rotated_perturbed * (1 - mask) + ori_perturbed.to(device) * mask

    return final_delta, final_kd, final_perturbed


def scaling_transform(delta, semantic_kd, perturbed, args, device):
    ratio = torch.empty(1).to(device)
    ratio = ratio.uniform_(args.scale_t_low, args.scale_t_high).item()
    final_delta = delta * ratio
    final_kd = semantic_kd * ratio
    final_perturbed = perturbed * ratio
    return final_delta, final_kd, final_perturbed


def get_length(length, num_block):
    length = int(length)
    rand = np.random.uniform(size=num_block)
    rand_norm = np.round(rand * length / rand.sum()).astype(np.int32)
    rand_norm[rand_norm < 1] = 1
    rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
    return tuple(rand_norm)


def shuffle_only(x, semantic_kd, perturbed, num_block):
    _, h, w = x.shape
    width_length, height_length = get_length(w, num_block=num_block), get_length(h, num_block=num_block)
    width_perm = np.random.permutation(np.arange(num_block))
    height_perm = np.random.permutation(np.arange(num_block))

    x_split_w = torch.split(x, width_length, dim=2)
    x_split_h_l = [torch.split(x_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in x_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    x_h_perm = torch.cat(shuffled_strips, dim=2)

    kd_split_w = torch.split(semantic_kd, width_length, dim=2)
    kd_split_h_l = [torch.split(kd_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in kd_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    kd_h_perm = torch.cat(shuffled_strips, dim=2)

    perturbed_split_w = torch.split(perturbed, width_length, dim=2)
    perturbed_split_h_l = [torch.split(perturbed_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in perturbed_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    perturbed_h_perm = torch.cat(shuffled_strips, dim=2)

    return x_h_perm, kd_h_perm, perturbed_h_perm


def rotate_fill_prior_PRO(delta, semantic_kd, perturbed_neg,perturbed_pos,args, random_batch, device='cpu',
                      interpolation=transforms.InterpolationMode.BILINEAR):
    ori = delta.clone().to(device)
    ori_kd = semantic_kd.clone().to(device)
    ori_perturbed_neg = perturbed_neg.clone().to(device)
    ori_perturbed_pos = perturbed_pos.clone().to(device)

    angle = truncated_normal(mean=0.0, std=args.angle, low=-args.angle, high=args.angle)
    # for delta rotate
    rotated_delta = TF.rotate(delta, angle, fill=0, interpolation=interpolation)
    mask = (rotated_delta == 0).float()
    final_delta = rotated_delta * (1 - mask) + ori.to(device) * mask

    # for semantic sample rotate
    rotated_kd = TF.rotate(semantic_kd, angle, fill=0, interpolation=interpolation)
    mask = (rotated_kd == 0).float()
    final_kd = rotated_kd * (1 - mask) + ori_kd.to(device) * mask

    rotated_perturbed_neg = TF.rotate(perturbed_neg, angle, fill=0, interpolation=interpolation)
    mask = (rotated_perturbed_neg == 0).float()
    final_perturbed_neg = rotated_perturbed_neg * (1 - mask) + ori_perturbed_neg.to(device) * mask

    rotated_perturbed_pos = TF.rotate(perturbed_pos, angle, fill=0, interpolation=interpolation)
    mask = (rotated_perturbed_pos == 0).float()
    final_perturbed_pos = rotated_perturbed_pos * (1 - mask) + ori_perturbed_pos.to(device) * mask

    return final_delta, final_kd, final_perturbed_neg, final_perturbed_pos


def scaling_transform_PRO(delta, semantic_kd, perturbed_neg, perturbed_pos, args, device):
    ratio = torch.empty(1).to(device)
    ratio = ratio.uniform_(args.scale_t_low, args.scale_t_high).item()
    final_delta = delta * ratio
    final_kd = semantic_kd * ratio
    final_perturbed_neg = perturbed_neg * ratio
    final_perturbed_pos = perturbed_pos * ratio
    return final_delta, final_kd, final_perturbed_neg,final_perturbed_pos


def shuffle_only_PRO(x, semantic_kd, perturbed_neg,perturbed_pos, num_block):
    _, h, w = x.shape
    width_length, height_length = get_length(w, num_block=num_block), get_length(h, num_block=num_block)
    width_perm = np.random.permutation(np.arange(num_block))
    height_perm = np.random.permutation(np.arange(num_block))

    x_split_w = torch.split(x, width_length, dim=2)
    x_split_h_l = [torch.split(x_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in x_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    x_h_perm = torch.cat(shuffled_strips, dim=2)

    kd_split_w = torch.split(semantic_kd, width_length, dim=2)
    kd_split_h_l = [torch.split(kd_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in kd_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    kd_h_perm = torch.cat(shuffled_strips, dim=2)

    perturbed_neg_split_w = torch.split(perturbed_neg, width_length, dim=2)
    perturbed_neg_split_h_l = [torch.split(perturbed_neg_split_w[i], height_length, dim=1) for i in width_perm]

    shuffled_strips = []

    for strip in perturbed_neg_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)
    perturbed_neg_h_perm = torch.cat(shuffled_strips, dim=2)

    perturbed_pos_split_w = torch.split(perturbed_pos, width_length, dim=2)
    perturbed_pos_split_h_l = [torch.split(perturbed_pos_split_w[i], height_length, dim=1) for i in width_perm]
    shuffled_strips = []
    for strip in perturbed_pos_split_h_l:
        shuffled_height_sections = [strip[i] for i in height_perm]
        shuffled_strip = torch.cat(shuffled_height_sections, dim=1)
        shuffled_strips.append(shuffled_strip)

    perturbed_pos_h_perm = torch.cat(shuffled_strips, dim=2)
    return x_h_perm, kd_h_perm, perturbed_neg_h_perm,perturbed_pos_h_perm

def shear_transform(
        delta, semantic_kd, args, device='cpu',
        interpolation=transforms.InterpolationMode.BILINEAR,
        eps=1e-6
):
    """
    对 delta 和 semantic_kd 同时做错切（Shear）变换，并用原图补回填充空洞。
    兼容 [C,H,W] 与 [B,C,H,W]；shear 角度单位为“度”。
    """
    # 随机方向
    sign_x = 1 if torch.rand(1) < 0.5 else -1
    sign_y = 1 if torch.rand(1) < 0.5 else -1
    args.shear = 1

    # 控制幅度分布
    magnitude_x = abs(truncated_normal(mean=0.0, std=args.shear / 5, low=-args.shear, high=args.shear))
    magnitude_y = abs(truncated_normal(mean=0.0, std=args.shear / 5, low=-args.shear, high=args.shear))

    shear_x = sign_x * magnitude_x
    shear_y = sign_y * magnitude_y

    # 备份原图（确保复制，不影响梯度图）
    ori = delta.clone()
    ori_kd = semantic_kd.clone()

    def _affine_same_shear(x):
        # 兼容 [C,H,W] 与 [B,C,H,W]
        if x.dim() == 3:  # [C,H,W]
            return TF.affine(
                x, angle=0, translate=(0, 0), scale=1.0,
                shear=(shear_x, shear_y), interpolation=interpolation, fill=0
            )
        elif x.dim() == 4:  # [B,C,H,W]
            outs = []
            for i in range(x.size(0)):
                outs.append(TF.affine(
                    x[i], angle=0, translate=(0, 0), scale=1.0,
                    shear=(shear_x, shear_y), interpolation=interpolation, fill=0
                ))
            return torch.stack(outs, dim=0)
        else:
            raise ValueError(f"Unsupported tensor shape: {x.shape}")

    # 执行几何变换
    sheared_delta = _affine_same_shear(delta)
    sheared_kd = _affine_same_shear(semantic_kd)

    # 生成“空洞”mask（更稳：近似零判断）
    mask_delta = (sheared_delta.abs() < eps).to(sheared_delta.dtype)
    mask_kd = (sheared_kd.abs() < eps).to(sheared_kd.dtype)

    # ✅ 用 clone() 避免 inplace 计算图冲突
    final_delta = sheared_delta * (1.0 - mask_delta) + ori.clone() * mask_delta
    final_kd = sheared_kd * (1.0 - mask_kd) + ori_kd.clone() * mask_kd

    return final_delta.to(device), final_kd.to(device)


def random_crop(X, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)):
    C, H, W = X.shape
    image_area = H * W

    for attempt in range(10):
        target_scale = random.uniform(scale[0], scale[1])
        target_ratio = random.uniform(ratio[0], ratio[1])

        target_area = image_area * target_scale
        target_width = int(round(math.sqrt(target_area * target_ratio)))
        target_height = int(round(math.sqrt(target_area / target_ratio)))

        if target_height <= H and target_width <= W:
            top = random.randint(0, H - target_height)
            left = random.randint(0, W - target_width)
            crop_x = X[:, top:top + target_height, left:left + target_width]
            return crop_x, target_height, target_width, top, left

    in_ratio = float(W) / float(H)
    if in_ratio < min(ratio):
        target_width = W
        target_height = int(round(W / min(ratio)))
    elif in_ratio > max(ratio):
        target_height = H
        target_width = int(round(H * max(ratio)))
    else:
        target_height = H
        target_width = W

    target_height = min(target_height, H)
    target_width = min(target_width, W)

    top = (H - target_height) // 2
    left = (W - target_width) // 2
    crop_x = X[:, top:top + target_height, left:left + target_width]
    return crop_x, target_height, target_width, top, left


def random_crop_and_resize(
        X,
        prior,
        scale_crop=(0.2, 1.0),
        ratio_crop=(3. / 4., 4. / 3.),
):
    B, C, H, W = X.shape
    original_size = (H, W)
    resized_images = []

    for i in range(B):
        image = X[i]
        crop_x, crop_h, crop_w, crop_top, crop_left = random_crop(
            image, scale=scale_crop, ratio=ratio_crop
        )
        resized_crop_x = transforms.Resize(original_size)(crop_x.unsqueeze(0)).squeeze(0)
        resized_images.append(resized_crop_x)

    resized_images = torch.stack(resized_images)

    return resized_images
