# AE-UAP

AE-UAP is a PyTorch research codebase for universal adversarial perturbations, centered on the AE-UAP method from *Improving Transferability of Data-Free Universal Adversarial Perturbations via Auxiliary Ensembles*.

The concise Chinese guide is available in [README_CN.md](./README_CN.md).

## Entry scripts

- `Create_data/main.py`: generate synthetic images
- `Aux_Ensemble_UAP_attack.py`: train UAPs
- `Transferable test.py`: evaluate transferability

## Layout

- `dataset/`: dataset loading and handcrafted priors
- `model/`: model loading, auxiliary models, and feature extraction
- `utils/`: argument handling and loss functions
- `Create_data/`: synthetic image generation
- `UAP Files/`: manually organized UAP files
- `result/`: training and evaluation outputs

## Pipeline

Algorithm flow
![Algorithm flow](docx/framework.png)

## Environment

Recommended:

- Python 3.9+
- PyTorch
- Linux or Windows

Install:

```bash
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

If you use a GPU, install the PyTorch build that matches your local CUDA setup.

## Dataset paths

The code first reads default dataset paths from `dataset/dataset_loader.py`. If those paths do not match your environment, pass them explicitly:

```bash
--train_dataset_path /your/path
--val_dataset_path /your/path
--test_dataset_path /your/path
```

## Generate synthetic images

```bash
python Create_data/main.py --surrogate_model vgg19 --save_path ./artifitial_imgs --start_num_classes 0 --end_num_classes 10 --create_img_num 5 --loss "focus_logit(max)"
```

## Train AE-UAP

```bash
python Aux_Ensemble_UAP_attack.py --surrogate_model vgg19 --target_model alexnet,vgg16,vgg19,resnet152,googlenet --train_dataset_name jigsaw --batch_size 100 --num_workers 0
```

Training outputs are usually saved under:

```text
result/<loss_function>/<timestamp>/
```

The `uap/` subdirectory contains saved `.npy` files.

## Evaluate transferability

Before evaluation, you only need:

- a usable `.npy` UAP file
- a readable test dataset path

The most reliable way is to pass both `--uap_path` and `--test_dataset_path` explicitly:

```bash
python "Transferable test.py" --attack_name AE-UAP --surrogate_model alexnet --uap_path "/your/path/to/alexnet_uap.npy" --test_dataset_name NIPS2017 --test_dataset_path "/your/path/to/NIPS2017" --target_model "alexnet,vgg16,vgg19,resnet152" --batch_size 10 --num_workers 0
```

Notes:

- The script evaluates one surrogate/UAP pair at a time.
- If `target_model` includes the surrogate itself, the result will include both white-box and black-box metrics.

For standard classification datasets, the evaluator uses `torchvision.datasets.ImageFolder`, so the test set should look like:

```text
/your/path/to/test_dataset/
  class_a/
  class_b/
```

Evaluation results are written to:

```text
result/transferable_test/<attack_name>/<surrogate_model>/<timestamp>/
```

Key files:

- `summary.json`: overall results
- `per_target.csv`: per-target results

Common `summary.json` fields:

- `white_box`: fooling rate on the source model
- `black_box_avg`: average fooling rate on other target models
- `all_target_avg`: average fooling rate across all target models

## Troubleshooting

### UAP file not found

Check:

- `--uap_path`
- `--attack_name`
- `--surrogate_model`

### Dataset path not found

Pass it explicitly:

```bash
--test_dataset_path /your/path
```

## Experiment results

### White-box attack results

![White-box attack results](docx/white.png)

### Black-box transfer results

![Black-box transfer results](docx/Transfer.png)
