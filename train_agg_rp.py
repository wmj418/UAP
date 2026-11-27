import argparse
import matplotlib.pyplot as plt
from torchvision import models
import torch
from trmuap_3_loss_copy import *  ## trmuap_agg
from functions import validate_arguments

import torch.backends.cudnn as cudnn
import numpy as np
import pandas as pd
import os



# download_path = 'TorchHub/'
download_path = './TorchHub/'
torch.hub.set_dir(download_path)


parser = argparse.ArgumentParser()
parser.add_argument('--surrogate_model', default='googlenet',
                    help='The substitute network eg. vgg19')
parser.add_argument('--target_model', default='googlenet',
                    help='The target model eg. vgg19')
parser.add_argument('--batch_size', type=int, default=64,
                    help='The batch size to use for training and testing')
parser.add_argument('--patience_interval', type=int, default=5,
                    help='The number of iterations to wait to verify convergence')
parser.add_argument('--val_dataset_name', default='imagenet',choices=['imagenet'],
                    help='The dataset to be used as test')

parser.add_argument('--p_active', default=True, type=bool,
                    help='maximize the positive activation the conv layer')
parser.add_argument('--p_rate', default=0.8, type=float,
                    help='positive proportion of conv layer used')
parser.add_argument('--n_active', default=True, type=bool,
                    help='minimize the negative activation the conv layer')
parser.add_argument('--n_rate', default=0.7, type=float,
                    help='negative proportion of conv layer used(deactivation)')

parser.add_argument('--seed', default=5289,
                    help='random seed')
parser.add_argument('--lam', default=1.,
                    help='the parameter of negative activation')
parser.add_argument('--epsilon', default=10.,
                    help='the infinite norm limitation of UAP')
parser.add_argument('--delta_size', default=224,
                    help='the size of delta')
parser.add_argument('--uap_lr', default=0.1,    #g-0.1 resnet-0.0035  v19-0.0021 v16-0.008
                    help='the leraning rate of UAP')

parser.add_argument('--prior', default='gauss',choices=['gauss','jigsaw',None,'agg'],
                    help='the range prior of perturbations')
parser.add_argument('--prior_batch', default=1,
                    help='the batch size of prior')
parser.add_argument('--std', default=5,
                    help='initialize the standard deviation of gaussian noise')
parser.add_argument('--fre', type=int, default=1,  #cos g4  res10  vgg19-10  v16-7
                    help='initialize the frequency of jigsaw image')
parser.add_argument('--uap_path', default=None,
                    help='the path of UAP')
parser.add_argument('--gauss_t0', default=400,
                    help='the threshold to adjust the increasing rate of standard deviation(gauss)')
parser.add_argument('--gauss_gamma', default=2,
                    help='the step size(gauss)')
parser.add_argument('--jigsaw_t0', type=int, default=600,   #cos g600   res100  v19-800  v16-750
                    help='the threshold to adjust the increasing rate of standard deviation(jigsaw)')
parser.add_argument('--jigsaw_gamma', type=int, default=3,   #cos g-3  res-2  v19-2  v16-1
                    help='the step size(jigsaw)')
parser.add_argument('--jigsaw_end_iter', default=6200,
                    help='the iterations which stop the increment of frequency(jigsaw)')

parser.add_argument('--dev', type=int, default=2, help='device')
parser.add_argument('--li_rate', type=float, default=0.953, help='limit to keep only results greater than the threshold')
parser.add_argument('--w_beta', type=int, default=1, help='device')
parser.add_argument('--w_gamma', type=int, default=50, help='device')

parser.add_argument('--p_lam', type=float, default=1.35, help='device')  #1.35
parser.add_argument('--p_norm_lam', type=float, default=0.3, help='device')
parser.add_argument('--n_lam', type=float, default=0.1, help='device') # 0.1
parser.add_argument('--beta_p', type=float, default=0.25, help='beta')  # 0.25
parser.add_argument('--beta_n', type=float, default=0.55, help='beta')  # 0.55

parser.add_argument('--method', type=str, default='CosineUAP', help='beta')  # GDUAP  CosineUAP

parser.add_argument('--max_iter', type=int, default=1700, help='max_iter')    #g-1700 res-1250 v19-1200  v16-1800
#best set-up p_rate, n_rate, lambda, prior strategy t0 gamma in alexnet and vgg
#alexnet 1.0,0.2,1.0, [gauss(std=10) 400,10]
#vgg16 0.8 0.7 1.0, [gauss(std=50) 400,2]
#vgg19 0.8 0.8 0.5, [gauss(std=10) 400,10]

#best set-up p_rate, n_rate, lambda, prior strategy in resnet152 and googlenet
#resnet152 0.3 0.2 1.5 [jigsaw for resnet152]
#googlenet 0.6 0.7 1.3 [jigsaw for googlenet]

if __name__ == '__main__':
    args = parser.parse_args()
    # args.beta_p = float(args.beta_p)/100
    # args.beta_n = float(args.beta_n)/100
    if args.method == 'CosineUAP':
        print('LR-{}_fre-{}_jigsaw_t0-{}_jigsaw_gamma-{}_max_iter-{}'.format(args.uap_lr, args.fre, args.jigsaw_t0, args.jigsaw_gamma, args.max_iter))
    elif args.method == 'GDUAP':
        print('LR-{}_method-{}'.format(args.uap_lr, args.method))
    validate_arguments(args.surrogate_model)
    validate_arguments(args.target_model)

    args.seed = int(args.seed)
    args.p_rate = float(args.p_rate)
    args.n_rate = float(args.n_rate)
    args.lam = float(args.lam)
    args.std = int(args.std)
    args.gauss_t0 = int(args.gauss_t0)
    args.gauss_gamma = int(args.gauss_gamma)
    ###################################
    args.epsilon = float(args.epsilon)/255
    ###################################
    if torch.cuda.is_available():
        # set the random seed
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)  # cpu
        torch.cuda.manual_seed(args.seed)  # gpu
        torch.cuda.manual_seed_all(args.seed)  # all gpus
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    if int(args.dev) == 0:
        device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")
    elif int(args.dev) == 1:
        device = torch.device('cuda:1' if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device('cuda:2' if torch.cuda.is_available() else "cpu")

    # cudnn.benchmark = True

    # for test

    # perpare for the surrogate model and target model
    model = prepare_for_model(args, args.surrogate_model, device, initialize=True)
    target_model = prepare_for_model(args, args.target_model, device, initialize=False)

    # craft UAP  by truncated ratio maximization or loading it from the file
    if args.uap_path == None:
        if args.method == 'TRMUAP':
            uap, best_uap, best_fooling_rate = truncated_ratio_maximization(model, args, device, prior=args.prior)
        elif args.method == 'GDUAP':
            uap, best_fooling_rate = gd_uap(model, args, device, prior=args.prior)
        elif args.method == 'CosineUAP':
            uap, best_fooling_rate = cosine_uap(model, args, device, prior=args.prior)
        else:
            print('error')
        print(f'the UAP of surrogate model {args.surrogate_model} is crfted.')
    else:
        uap = get_uap(args.uap_path, device)

    if args.method == 'TRMUAP':
        if best_fooling_rate > 0.9:
            test_loader = get_data_loader(args.val_dataset_name, batch_size=args.batch_size, shuffle=False, analyze=True, seed=args.seed)

            final_fooling_rate_best = get_fooling_rate(target_model, torch.clamp(best_uap, -args.epsilon, args.epsilon),
                                                       test_loader,
                                                       device)
            print(f'best---the FR of UAP ({args.surrogate_model}) on ({args.target_model}) is {final_fooling_rate_best}')

            if final_fooling_rate_best > args.li_rate:
                filename = f"test_PN/UAP_{args.surrogate_model}_Plam{args.p_lam}_Nlam{args.n_lam}_Pn{args.p_norm_lam}" \
                           f"_seed={args.seed}_ASR={final_fooling_rate_best}"
                np.save(filename, best_uap.cpu().detach().numpy())

            final_fooling_rate_last = get_fooling_rate(target_model, torch.clamp(uap, -args.epsilon, args.epsilon), test_loader,
                                                  device)
            print(f'last---the FR of UAP ({args.surrogate_model}) on ({args.target_model}) is {final_fooling_rate_last}')

            # filename = f"perturbations/uap_{args.surrogate_model}_p{args.p_rate}" \
            #            f"_n{args.n_rate}_seed={args.seed}_lam{args.lam}_prior={args.prior}_ASR={final_fooling_rate}"
            if final_fooling_rate_last > args.li_rate:
                filename = f"test_PN/UAP_{args.surrogate_model}_Plam{args.p_lam}_Nlam{args.n_lam}_Pn{args.p_norm_lam}" \
                           f"_seed={args.seed}_ASR={final_fooling_rate_last}"
                np.save(filename, uap.cpu().detach().numpy())
    elif args.method == 'GDUAP' or args.method == 'CosineUAP':
        if best_fooling_rate >= 0.42:
            test_loader = get_data_loader(args.val_dataset_name, batch_size=args.batch_size, shuffle=False, analyze=True,
                                      seed=args.seed)
            final_fooling_rate_best = get_fooling_rate(target_model, torch.clamp(uap, -args.epsilon, args.epsilon),
                                                   test_loader,
                                                   device)
            print(f'best---the FR of UAP ({args.surrogate_model}) on ({args.target_model}) is {final_fooling_rate_best}')
            filename = f"test_PN/{args.method}/{args.method}_{args.surrogate_model}" \
                       f"_seed={args.seed}_ASR={final_fooling_rate_best}"
            np.save(filename, uap.cpu().detach().numpy())
    else:
        print('error')
    print('finish')



