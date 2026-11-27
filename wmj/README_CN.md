# AE-UAP中文说明

本仓库是一个基于 PyTorch 的通用对抗扰动研究代码库，核心围绕 AE-UAP 方法展开，对应论文 *Improving Transferability of Data-Free Universal Adversarial Perturbations via Auxiliary Ensembles*。

## 入口脚本

- `Create_data/main.py`：生成合成图像
- `Aux_Ensemble_UAP_attack.py`：训练 UAP
- `Transferable test.py`：评测迁移效果

## 目录

- `dataset/`：数据集加载与人工先验
- `model/`：模型加载、辅助模型与特征提取
- `utils/`：参数与损失函数
- `Create_data/`：合成图像生成
- `UAP Files/`：手动整理的 UAP 文件
- `result/`：训练和评测输出

## 管道

算法流程
![算法流程](docx/framework.png)

## 环境

推荐：

- Python 3.9+
- PyTorch
- Linux 或 Windows

安装：

```bash
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

如果使用 GPU，请安装与你本机 CUDA 对应的 PyTorch 版本。

## 数据集路径

代码会优先从 `dataset/dataset_loader.py` 里的 `datasets_paths` 读取默认路径；如果与你的环境不一致，直接在命令行传：

```bash
--train_dataset_path /your/path
--val_dataset_path /your/path
--test_dataset_path /your/path
```

## 生成合成图像

```bash
python Create_data/main.py --surrogate_model vgg19 --save_path ./artifitial_imgs --start_num_classes 0 --end_num_classes 10 --create_img_num 5 --loss "focus_logit(max)"
```

## 训练 AE-UAP

```bash
python Aux_Ensemble_UAP_attack.py --surrogate_model vgg19 --target_model alexnet,vgg16,vgg19,resnet152,googlenet --train_dataset_name jigsaw --batch_size 100 --num_workers 0
```

训练结果通常保存在：

```text
result/<loss_function>/<timestamp>/
```

其中 `uap/` 目录下会有保存的 `.npy` 文件。

## 迁移评测

评测前只需要确认两件事：

- 你有一个可用的 `.npy` 格式 UAP 文件
- 你有一个可读取的测试集路径

最稳妥的评测方式是显式传入 `--uap_path` 和 `--test_dataset_path`：

```bash
python "Transferable test.py" --attack_name AE-UAP --surrogate_model alexnet --uap_path "/your/path/to/alexnet_uap.npy" --test_dataset_name NIPS2017 --test_dataset_path "/your/path/to/NIPS2017" --target_model "alexnet,vgg16,vgg19,resnet152" --batch_size 10 --num_workers 0
```

说明：

- 该脚本一次评测一个 surrogate 对应的一个 UAP 文件
- 如果 `target_model` 中包含 `surrogate_model` 本身，就会同时得到白盒和黑盒结果

测试集对普通分类数据默认按 `torchvision.datasets.ImageFolder` 读取，因此目录结构应类似：

```text
/your/path/to/test_dataset/
  class_a/
  class_b/
```

评测结果会输出到：

```text
result/transferable_test/<attack_name>/<surrogate_model>/<timestamp>/
```

其中：

- `summary.json`：整体结果
- `per_target.csv`：逐目标模型结果

`summary.json` 里最常用的字段：

- `white_box`：源模型上的 fooling rate
- `black_box_avg`：其他目标模型上的平均 fooling rate
- `all_target_avg`：所有目标模型的平均 fooling rate

## 常见问题

### 找不到 UAP 文件

优先检查：

- `--uap_path` 是否正确
- `--attack_name` 与 `--surrogate_model` 是否和文件命名一致

### 数据集路径不正确

直接显式传入：

```bash
--test_dataset_path /your/path
```

## 实验结果

### 白盒攻击结果

![白盒攻击结果](docx/white.png)

### 黑盒迁移结果

![黑盒迁移结果](docx/Transfer.png)


