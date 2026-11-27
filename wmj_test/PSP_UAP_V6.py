import copy

import torch.nn.functional
import torch.optim as optim
import torch.storage
from loss import *

debug = False


# 先学习高斯再学习拼图数据的改进版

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

                # 确保 gauss_batch 和 delta 都在同一个设备上
                if gauss_batch is not None:
                    gauss_batch = gauss_batch.to(device)  # 移动 gauss_batch 到目标设备
                    print("Gauss batch generated successfully.")
                else:
                    print("Gauss batch is None.")

                if args2.surrogate_model == 'resnet152':
                    args2 = curriculum_strategy_jigsaw_resnet152(iter_num, args2)
                elif args2.surrogate_model in ['googlenet', 'inception_v3']:
                    args2 = curriculum_strategy_jigsaw_googlenet(iter_num, args2)
                args2 = curriculum_strategy_jigsaw(iter_num, args2)
                jigsaw_batch = get_jigsaw(delta, args2, filter=True)

                # 确保 jigsaw_batch 生成成功
                if jigsaw_batch is not None:
                    jigsaw_batch = jigsaw_batch.to(device)  # 移动 jigsaw_batch 到目标设备
                    print("Jigsaw batch generated successfully.")
                else:
                    print("Jigsaw batch is None.")
                if gauss_batch is not None and jigsaw_batch is not None:
                    example_prior_gauss = delta + gauss_batch.to(device)
                    example_prior_jigsaw = delta + jigsaw_batch.to(device)
                    # 将先验图像转到 device（不加扰动）
                    semantic_gauss_priors = example_prior_gauss.repeat(num_copise, 1, 1, 1).to(device)
                    semantic_jigsaw_priors = example_prior_jigsaw.repeat(num_copise, 1, 1, 1).to(device)
                    for j in range(semantic_gauss_priors.size(0)):
                        semantic_gauss_priors[j] = random_crop_and_resize(semantic_gauss_priors[j].unsqueeze(0),
                                                                       prior=gauss_batch,
                                                                       scale_crop=(0.08, 1),
                                                                       ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)
                    for j in range(semantic_jigsaw_priors.size(0)):
                        semantic_jigsaw_priors[j] = random_crop_and_resize(semantic_jigsaw_priors[j].unsqueeze(0),
                                                                        prior=jigsaw_batch,
                                                                        scale_crop=(0.08, 1),
                                                                        ratio_crop=(3. / 4., 4. /3.)).squeeze(0)
                    delta_gauss_repeat = delta.repeat(num_copise * gauss_batch.size(0), 1, 1, 1)
                    delta_jigsaw_repeat = delta.repeat(num_copise * jigsaw_batch.size(0), 1, 1, 1)
                    semantic_gauss_delta = semantic_gauss_priors.detach() + delta_gauss_repeat
                    semantic_jigsaw_delta = semantic_jigsaw_priors.detach() + delta_jigsaw_repeat
                    semantic_gauss_prior_kd = semantic_gauss_priors.clone().detach()
                    semantic_jigsaw_prior_kd = semantic_jigsaw_priors.clone().detach()
                    if args.input_transform:
                        for j in range(semantic_gauss_delta.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                semantic_gauss_delta[j], semantic_gauss_prior_kd[j] = rotate_fill_prior(
                                    semantic_gauss_delta[j], semantic_gauss_prior_kd[j], args1 , random_batch,
                                    device=device)

                            elif 1 / 3 <= prob.item() < 2 / 3:
                                semantic_gauss_delta[j], semantic_gauss_prior_kd[j] = scaling_transform(
                                    semantic_gauss_delta[j], semantic_gauss_prior_kd[j], args1 , device=device)

                            else:
                                semantic_gauss_delta[j], semantic_gauss_prior_kd[j] = shuffle_only(
                                    semantic_gauss_delta[j], semantic_gauss_prior_kd[j],
                                    num_block=args1.shuffle_block)

                        for i in range(semantic_jigsaw_delta.size(0)):
                            prob = torch.rand(1)
                            if prob.item() < 1 / 3:
                                semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i] = rotate_fill_prior(
                                    semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i], args2, random_batch,
                                    device=device)

                            elif 1 / 3 <= prob.item() < 2 / 3:
                                semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i] = scaling_transform(
                                    semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i], args2, device=device)

                            else:
                                semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i] = shuffle_only(
                                    semantic_jigsaw_delta[i], semantic_jigsaw_prior_kd[i],
                                    num_block=args2.shuffle_block)

                    model.zero_grad()
                    if args.re_weight != True:
                        loss_gauss = l2_layer_loss(model, semantic_gauss_delta, args1, device)
                        loss_jigsaw = l2_layer_loss(model, semantic_jigsaw_delta, args2, device)
                    else:
                        loss_gauss = l2_layer_loss_weight(model, semantic_gauss_delta, semantic_gauss_prior_kd, args1,
                                                          num_copise, device)
                        loss_jigsaw = l2_layer_loss_weight(model, semantic_jigsaw_delta, semantic_jigsaw_prior_kd, args2,
                                                          num_copise, device)

                    print(f"Gauss_Loss: {loss_gauss.item()},Jigsaw_Loss: {loss_jigsaw.item()}")
                    # 根据 loss 选择更合适的 batch
                    if loss_gauss < loss_jigsaw:
                        random_batch = gauss_batch
                        args.prior_batch=random_batch.size(0)
                        countgauss += random_batch.size(0) * num_copise
                        print("Selected Gauss batch based on KL.")
                    else:
                        random_batch = jigsaw_batch
                        args.prior_batch = random_batch.size(0)
                        countjigsaw += random_batch.size(0) * num_copise
                        print("Selected Jigsaw batch based on KL.")
                elif gauss_batch is not None:
                    random_batch = gauss_batch
                    args.prior_batch = random_batch.size(0)
                    countgauss += random_batch.size(0) * num_copise
                    print("Only Gauss batch available.")
                elif jigsaw_batch is not None:
                    random_batch = jigsaw_batch
                    args.prior_batch = random_batch.size(0)
                    countjigsaw += random_batch.size(0) * num_copise
                    print("Only Jigsaw batch available.")
                else:
                    random_batch = None
                    print("No valid batch available.")
        # 构造 final prior
        if random_batch is not None:
            example_prior = delta + random_batch.to(device)
        else:
            example_prior = delta
        semantic_priors = example_prior.repeat(num_copise, 1, 1, 1).to(device)
        for j in range(semantic_priors.size(0)):
            semantic_priors[j] = random_crop_and_resize(semantic_priors[j].unsqueeze(0),
                                                        prior=random_batch,
                                                        scale_crop=(0.08, 1),
                                                        ratio_crop=(3. / 4., 4. / 3.)).squeeze(0)
        delta_repeat = delta.repeat(num_copise * args.prior_batch, 1, 1, 1)
        semantic_delta = semantic_priors.detach() + delta_repeat
        semantic_priors_kd = semantic_priors.clone().detach()
        if args.input_transform:
            for j in range(semantic_delta.size(0)):
                prob = torch.rand(1)
                if prob.item() < 1 / 3:
                    semantic_delta[j], semantic_priors_kd[j] = rotate_fill_prior(semantic_delta[j],
                                                                                 semantic_priors_kd[j], args,
                                                                                 random_batch, device=device)

                elif 1 / 3 <= prob.item() < 2 / 3:
                    semantic_delta[j], semantic_priors_kd[j] = scaling_transform(semantic_delta[j],
                                                                                 semantic_priors_kd[j], args,
                                                                                 device=device)

                else:
                    semantic_delta[j], semantic_priors_kd[j] = shuffle_only(semantic_delta[j], semantic_priors_kd[j],
                                                                            num_block=args.shuffle_block)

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
