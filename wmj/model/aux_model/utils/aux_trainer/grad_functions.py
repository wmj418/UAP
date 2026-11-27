import torch


def get_grad_norm(model):
    total_norm = 0.0
    count = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item()
            count += 1
    return total_norm / max(count, 1)

def get_grad_mean(model):   
    grads = []  # 创建一个列表用于存储每一层参数梯度绝对值的均值
    for p in model.parameters():    # 遍历模型的所有参数
        if p.grad is not None:  # 如果该参数有梯度（在 backward() 之后才成立）
            grads.append(p.grad.abs().mean().item())    # 取梯度的绝对值均值（标量），并保存到列表
    return sum(grads) / len(grads) if grads else 0.0    # 如果有梯度，则返回所有梯度均值的平均值，否则返回 0.0


def get_relative_grad(model):   # 用于存储相对梯度（梯度均值 / 权重均值）
    rels = []   # 遍历模型参数
    for p in model.parameters():    # 如果当前参数存在梯度
        if p.grad is not None:  # 计算相对梯度：梯度均值 / (参数绝对值均值 + 防止除零的1e-8)
            rel = (p.grad.data.abs().mean() / (p.data.abs().mean() + 1e-8)).item()  # 保存相对梯度
            rels.append(rel)    # 返回相对梯度的平均值，否则返回 0.0
    return sum(rels) / len(rels) if rels else 0.0


def grad_check(model):  # 设置一个检测阈值，用于判断是否出现梯度爆炸
    max_grad_norm = 1000    # 初始化总梯度范数（L2 norm^2）
    total_grad_norm = 0  # 遍历所有可训练参数
    for param in model.parameters():    # 如果该参数在 backward() 后有梯度
        if param.grad is not None:  # 计算梯度张量的 L2 范数（即 sqrt(sum(g^2))）
            param_norm = param.grad.data.norm(2)    # L2 norm^2 累加到 total_grad_norm
            total_grad_norm += param_norm.item() ** 2
    total_grad_norm = total_grad_norm ** 0.5    # 最后取平方根得到整个模型的梯度 L2 范数
    
    if total_grad_norm > max_grad_norm or total_grad_norm != total_grad_norm:   # 如果梯度范数超过阈值，或 total_grad_norm != total_grad_norm（即 NaN）
        print(f"检测到梯度爆炸！梯度范数：{total_grad_norm:.4f}")   # 打印警告信息
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.01)   # 对所有参数执行梯度裁剪（clip）避免继续恶化
    return total_grad_norm   # 返回当前梯度范数，便于记录和分析


