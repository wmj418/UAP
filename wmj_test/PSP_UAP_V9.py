import copy

import torch.nn.functional
import torch.optim as optim
import torch.nn.functional as F
import torch.storage
from SPL_UAP.strategy import *
from loss import *

debug = False


#  通过比较不同组产生的delta在两组图像上的KL散度，然后选取delta作为下一轮的delta,结果最后的结果比较差

def psp_uap(model, args, device, prior=False ):
    max_iter = 10000
    size = args.delta_size
    countgauss = 0
    countjigsaw = 0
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

    print(f"Initial norm: {torch.norm(delta, p=np.inf)}")

    optimizer = optim.Adam([delta], lr=args.uap_lr)

    val_loader, _ = get_data_loader(args.val_dataset_name, args.data_path, args.surrogate_model,
                                    batch_size=args.batch_size)
    for i in tqdm(range(max_iter)):
        optimizer.zero_grad()
        iter_num += 1
        iter_since_last_fooling += 1

        # 初始化，避免 random_batch 未定义报错
        random_batch = None

        if prior is not None:
            if prior == 'gauss':
                args = curriculum_strategy_gauss(iter_num, args)
                random_batch = get_gauss_prior(args=args)
                countgauss += 1

            elif prior == 'jigsaw':
                if args.surrogate_model == 'resnet152':
                    args = curriculum_strategy_jigsaw_resnet152(iter_num, args)
                elif args.surrogate_model in ['googlenet', 'inception_v3']:
                    args = curriculum_strategy_jigsaw_googlenet(iter_num, args)
                else:
                    args = curriculum_strategy_jigsaw(iter_num, args)
                random_batch = get_jigsaw(delta, args, filter=True)
                countjigsaw +=1

            if prior == 'hybrid':
                # 获取两个先验
                args1 = copy.deepcopy(args)
                args2 = copy.deepcopy(args)
                args1 = curriculum_strategy_gauss(iter_num, args1)
                gauss_batch = get_gauss_prior(args=args1)

                if gauss_batch is not None:
                    gauss_batch = gauss_batch.to(device)
                    print("Gauss batch generated successfully.")
                else:
                    print("Gauss batch is None.")

                if args2.surrogate_model == 'resnet152':
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                elif args2.surrogate_model in ['googlenet', 'inception_v3']:
                    args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                if jigsaw_batch is not None:
                    jigsaw_batch = jigsaw_batch.to(device)
                    print("Jigsaw batch generated successfully.")
                else:
                    print("Jigsaw batch is None.")

                # 初始化 delta
                delta_gauss = delta.clone().detach().requires_grad_(True).to(device)
                delta_jigsaw = delta.clone().detach().requires_grad_(True).to(device)

                optimizer_gauss = torch.optim.Adam([delta_gauss], lr=args.uap_lr)
                optimizer_jigsaw = torch.optim.Adam([delta_jigsaw], lr=args.uap_lr)

                if gauss_batch is not None:
                    example_gauss = delta_gauss + gauss_batch
                    semantic_gauss = example_gauss.repeat(num_copise, 1, 1, 1)
                    for j in range(semantic_gauss.size(0)):
                        semantic_gauss[j] = random_crop_and_resize(semantic_gauss[j].unsqueeze(0),
                                                                   prior=gauss_batch,
                                                                   scale_crop=(0.08, 1),
                                                                   ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)
                    delta_gauss_repeat = delta_gauss.repeat(num_copise * gauss_batch.size(0), 1, 1, 1)
                    semantic_delta_gauss = semantic_gauss.detach() + delta_gauss_repeat
                    semantic_gauss_kd = semantic_gauss.clone().detach()

                    if args.input_transform:
                        for j in range(semantic_delta_gauss.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                semantic_delta_gauss[j], semantic_gauss_kd[j] = rotate_fill_prior(
                                    semantic_delta_gauss[j], semantic_gauss_kd[j], args1, gauss_batch, device=device)
                            elif prob.item() < 2 / 3:
                                semantic_delta_gauss[j], semantic_gauss_kd[j] = scaling_transform(
                                    semantic_delta_gauss[j], semantic_gauss_kd[j], args1, device=device)
                            else:
                                semantic_delta_gauss[j], semantic_gauss_kd[j] = shuffle_only(
                                    semantic_delta_gauss[j], semantic_gauss_kd[j], num_block=args1.shuffle_block)

                    model.zero_grad()
                    optimizer_gauss.zero_grad()
                    if args.re_weight:
                        loss_gauss = l2_layer_loss_weight(model, semantic_delta_gauss, semantic_gauss_kd, args1,
                                                          num_copise, device)
                    else:
                        loss_gauss = l2_layer_loss(model, semantic_delta_gauss, args1, device)
                    loss_gauss.backward()
                    optimizer_gauss.step()
                    with torch.no_grad():
                        delta_gauss.clamp_(xi_min, xi_max)

                if jigsaw_batch is not None:
                    example_jigsaw = delta_jigsaw + jigsaw_batch
                    semantic_jigsaw = example_jigsaw.repeat(num_copise, 1, 1, 1)
                    for j in range(semantic_jigsaw.size(0)):
                        semantic_jigsaw[j] = random_crop_and_resize(semantic_jigsaw[j].unsqueeze(0),
                                                                    prior=jigsaw_batch,
                                                                    scale_crop=(0.08, 1),
                                                                    ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)
                    delta_jigsaw_repeat = delta_jigsaw.repeat(num_copise * jigsaw_batch.size(0), 1, 1, 1)
                    semantic_delta_jigsaw = semantic_jigsaw.detach() + delta_jigsaw_repeat
                    semantic_jigsaw_kd = semantic_jigsaw.clone().detach()

                    if args.input_transform:
                        for j in range(semantic_delta_jigsaw.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                semantic_delta_jigsaw[j], semantic_jigsaw_kd[j] = rotate_fill_prior(
                                    semantic_delta_jigsaw[j], semantic_jigsaw_kd[j], args2, jigsaw_batch, device=device)
                            elif prob.item() < 2 / 3:
                                semantic_delta_jigsaw[j], semantic_jigsaw_kd[j] = scaling_transform(
                                    semantic_delta_jigsaw[j], semantic_jigsaw_kd[j], args2, device=device)
                            else:
                                semantic_delta_jigsaw[j], semantic_jigsaw_kd[j] = shuffle_only(
                                    semantic_delta_jigsaw[j], semantic_jigsaw_kd[j], num_block=args2.shuffle_block)

                    model.zero_grad()
                    optimizer_jigsaw.zero_grad()
                    if args.re_weight:
                        loss_jigsaw = l2_layer_loss_weight(model, semantic_delta_jigsaw, semantic_jigsaw_kd, args2,
                                                           num_copise, device)
                    else:
                        loss_jigsaw = l2_layer_loss(model, semantic_delta_jigsaw, args2, device)
                    loss_jigsaw.backward()
                    optimizer_jigsaw.step()
                    with torch.no_grad():
                        delta_jigsaw.clamp_(xi_min, xi_max)
                # 最终选择或融合
                if gauss_batch is not None and jigsaw_batch is not None:
                    gauss_prior = gauss_batch.detach().to(device)
                    jigsaw_prior = jigsaw_batch.detach().to(device)
                    # 一张一张加扰动，构造 semantic 图像
                    gauss_semantic_delta_gauss_list = []
                    gauss_semantic_delta_jigsaw_list = []
                    jigsaw_semantic_delta_gauss_list = []
                    jigsaw_semantic_delta_jigsaw_list = []
                    for i in range(gauss_batch.size(0)):
                        gauss_semantic_delta_gauss_list .append((delta_gauss.squeeze(0) + gauss_batch[i]).detach())
                        gauss_semantic_delta_jigsaw_list.append((delta_jigsaw.squeeze(0) + gauss_batch[i]).detach())
                    for i in range(jigsaw_batch.size(0)):
                        jigsaw_semantic_delta_gauss_list.append((delta_gauss.squeeze(0) + jigsaw_batch[i]).detach())
                        jigsaw_semantic_delta_jigsaw_list.append((delta_jigsaw.squeeze(0) + jigsaw_batch[i]).detach())
                    # 合并为完整 batch
                    gauss_semantic_delta_gauss = torch.stack(gauss_semantic_delta_gauss_list, dim=0).to(device)
                    gauss_semantic_delta_jigsaw = torch.stack(gauss_semantic_delta_jigsaw_list, dim=0).to(device)
                    jigsaw_semantic_delta_gauss = torch.stack(jigsaw_semantic_delta_gauss_list, dim=0).to(device)
                    jigsaw_semantic_delta_jigsaw = torch.stack(jigsaw_semantic_delta_jigsaw_list, dim=0).to(device)
                    # 计算 logits
                    with torch.no_grad():
                        logits_gauss_prior = model(gauss_prior)
                        logits_gauss_semantic_delta_gauss = model(gauss_semantic_delta_gauss)
                        logits_gauss_semantic_delta_jigsaw = model(gauss_semantic_delta_jigsaw)
                        logits_jigsaw_prior = model(jigsaw_prior)
                        logits_jigsaw_semantic_delta_gauss = model(jigsaw_semantic_delta_gauss)
                        logits_jigsaw_semantic_delta_jigsaw = model(jigsaw_semantic_delta_jigsaw)

                        def compute_kl_div(p_logits, q_logits):
                            p = F.log_softmax(p_logits / T, dim=-1)
                            q = F.softmax(q_logits / T, dim=-1)
                            return F.kl_div(p, q, reduction='batchmean') * (T ** 2)

                        # 温度参数
                        T = 1.0
                        # 计算 KL 散度
                        kl_delta_gauss = compute_kl_div(logits_gauss_prior,  logits_gauss_semantic_delta_gauss)+compute_kl_div(logits_jigsaw_prior,logits_jigsaw_semantic_delta_gauss)
                        kl_delta_jigsaw = compute_kl_div(logits_gauss_prior,  logits_gauss_semantic_delta_jigsaw)+compute_kl_div(logits_jigsaw_prior,logits_jigsaw_semantic_delta_jigsaw)
                        print(f"KL Gauss: { kl_delta_gauss.item()}, KL Jigsaw: {kl_delta_jigsaw.item()}")
                    if kl_delta_gauss > kl_delta_jigsaw:
                        delta = delta_gauss
                        countgauss += gauss_batch.size(0) * num_copise
                        print("Selected Gauss batch .")
                    else:
                        delta = delta_jigsaw
                        countjigsaw += jigsaw_batch.size(0) * num_copise
                        print("Selected jigsaw batch .")
                elif gauss_batch is not None:
                    delta = delta_gauss
                    countgauss += gauss_batch.size(0) * num_copise
                elif jigsaw_batch is not None:
                    delta = delta_jigsaw
                    countjigsaw += jigsaw_batch.size(0) * num_copise
                else:
                    print("No valid batch available.")

        sat_prev = np.copy(sat)
        sat = get_rate_of_saturation(delta.cpu().detach().numpy(), xi_max)
        sat_change = np.abs(sat - sat_prev)

        if sat_change < sat_threshold and sat > sat_min:
            if debug:
                print(
                    f"Saturated delta in iter {i} with {sat} > {sat_min}\nChange in saturation: {sat_change} < {sat_threshold}\n")
            sat_should_rescale = True

        if iter_since_last_fooling > 400 or (sat_should_rescale and iter_since_last_fooling > 200):
            iter_since_last_fooling = 0
            print(f"\n高斯图像：{countgauss} 拼图图像：{countjigsaw}")
            print("\nGetting latest fooling rate...")

            current_fooling_rate = get_fooling_rate(model, torch.clamp(delta, xi_min, xi_max), val_loader, device)
            print(f"\nLatest fooling rate: {current_fooling_rate}")

            if current_fooling_rate > best_fooling_rate:
                print(f"Best fooling rate thus far: {current_fooling_rate}")
                best_fooling_rate = current_fooling_rate
                best_uap = delta
            else:
                iter_since_last_best += 1

            if iter_since_last_best >= args.patience_interval:
                break

        if sat_should_rescale:
            if iter_since_last_best < args.patience_interval - 1:
                with torch.no_grad():
                    delta.data = delta.data / 2
            else:
                with torch.no_grad():
                    delta.data = delta.data * 0.8
            sat_should_rescale = False

    return best_uap
