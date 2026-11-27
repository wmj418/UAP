import torch
import torch.nn.functional as F

def pgd_attack(model, loss_fn, images, labels, epsilon, iter_num=2):
    step_size = 1   # 步长
    x_max = 1   # 待定
    if images.min() < 0:
        x_min = -1
    else:
        x_min = 0
    raw_images = images.clone().detach().to(images.device)
    raw_images.requires_grad = True
    perturbed_images = raw_images + 0.001 * torch.randn(raw_images.shape).to(images.device)    # 小扰动初始化
    perturbed_images = torch.clamp(perturbed_images, x_min, x_max)
    for i in range(iter_num):   # 迭代进行pgd攻击
        outputs = model(model,perturbed_images)
        loss = loss_fn(outputs, labels)
        grad = torch.autograd.grad(loss, perturbed_images)[0].sign()
        perturbed_images = perturbed_images + step_size * grad  # 梯度上升
        eps = torch.clamp(perturbed_images - raw_images, min=-epsilon, max=epsilon) # 投影到epsilon球内
        perturbed_images = torch.clamp(raw_images + eps, x_min, x_max)
        # perturbed_images = perturbed_images.detach()  # 取消梯度计算
    return perturbed_images

def pgd_adaptive_step_size(model, x_nat, y, gdnorm, epsilon):  # 获取对抗自适应步长
    beta = 0.5  # 硬度动量？
    c = 0.01    # 梯度对动量的影响系数
    x_max = 1   # 待定
    if x_nat.min() < 0:
        x_min = -1
    else:
        x_min = 0
    max_step_size = 14
    min_step_size = 4
    model.eval()
    x_adv = x_nat + (torch.rand(x_nat.shape, dtype=torch.float32, device=x_nat.device) * 2 - 1) * epsilon
    x_adv.requires_grad_()
    with torch.enable_grad():
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, [x_adv])[0]
    with torch.no_grad():
        cur_gdnorm = torch.norm(grad.view(len(x_adv), -1), dim=1).detach() ** 2 * (1 - beta) + gdnorm * beta
        step_sizes = 1 / (1 + torch.sqrt(cur_gdnorm) / c) * 2 * 8 / 255
        step_sizes = torch.clamp(step_sizes, min_step_size, max_step_size)
    step_sizes = step_sizes.view(-1, 1, 1, 1).expand_as(grad)
    x_adv = x_adv.detach() + step_sizes * torch.sign(grad.detach())
    x_adv = torch.min(torch.max(x_adv, x_nat - epsilon), x_nat + epsilon)
    x_adv = torch.clamp(x_adv, x_min, x_max)

    return x_adv, cur_gdnorm