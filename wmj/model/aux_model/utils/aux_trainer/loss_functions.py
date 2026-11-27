from model.aux_model.base_modules import BaseAuxModel
from model.train.loss_function import compute_diff, KL_Divergence, ND_loss

def get_train_loss(aux_model:BaseAuxModel,
                   alpha,
                   outputs,
                   softmax_outputs,
                   logit_labels,
                   hard_labels,
                   soft_labels
                   ):
    if "ce" in aux_model.train_mode or aux_model.train_mode in ["PGD","FGSM","ATAS"]:
        base_loss = compute_diff(outputs, hard_labels,"CE")
        diff_loss = 0
        loss = base_loss + diff_loss
    elif "distillation" in aux_model.train_mode:
        base_loss = KL_Divergence(outputs, logit_labels, temperature=1)
        diff_loss = 0
        loss = base_loss + diff_loss
    elif "diff_cos" in aux_model.train_mode:
        base_loss = compute_diff(outputs, hard_labels,"CE")
        diff_loss = 1 - compute_diff(softmax_outputs,soft_labels,"COS") # 还原为相似度
        loss = (1-alpha) * base_loss + alpha * diff_loss    # 最小化基础损失与相似度
    elif "diff_kl" in aux_model.train_mode: # 使用无目标知识进行攻击
        base_loss = compute_diff(outputs, hard_labels,"CE")
        diff_loss = ND_loss(outputs, logit_labels, logit_labels.argmax(dim=-1).detach(), alpha=0, beta=1, temperature=10)
        loss = (1-alpha) * base_loss + alpha * diff_loss
    elif "diff_ce" in aux_model.train_mode:
        base_loss = compute_diff(outputs, hard_labels,"CE")
        diff_loss = compute_diff(softmax_outputs,soft_labels,"CE")
        loss = (1-alpha) * base_loss - alpha * diff_loss
    else:
        assert 0
    return base_loss,diff_loss,loss