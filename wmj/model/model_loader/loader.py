import os
from typing import List, Optional, Tuple, Union

import torch
import torchvision
from timm import create_model

from .clip_models.load_models import load_model
from .torch_nets import (
    tf2torch_adv_inception_v3,
    tf2torch_ens3_adv_inc_v3,
    tf2torch_ens4_adv_inc_v3,
    tf2torch_ens_adv_inc_res_v2,
)


def _load_torchvision_model(model_name, pretrained=True):
    builders = {
        "alexnet": torchvision.models.alexnet,
        "vgg16": torchvision.models.vgg16,
        "vgg11": torchvision.models.vgg11,
        "vgg13": torchvision.models.vgg13,
        "vgg19": torchvision.models.vgg19,
        "vgg19_bn": torchvision.models.vgg19_bn,
        "resnet50": torchvision.models.resnet50,
        "resnet101": torchvision.models.resnet101,
        "resnet152": torchvision.models.resnet152,
        "googlenet": torchvision.models.googlenet,
        "densenet121": torchvision.models.densenet121,
        "densenet161": torchvision.models.densenet161,
        "inception-v3": torchvision.models.inception_v3,
    }
    if model_name not in builders:
        raise AssertionError(f"invalid model: {model_name}")
    return builders[model_name](pretrained=pretrained)


def prepare_for_model(args, model_name, device, pretrained=True):
    """
    Return a pretrained model on device.
    """
    if not model_name:
        raise AssertionError(f"model_name:{model_name} invalid")

    if "adv" in model_name:
        base_path = "./Checkpoints/torch_nets"
        if model_name == "adv_inception_v3":
            net = tf2torch_adv_inception_v3
            model_path = os.path.join(
                base_path, "models_weight", "tf2torch_adv_inception_v3.npy"
            )
            model = net.KitModel(model_path).to(device)
        elif model_name == "ens3_adv_inception_v3":
            net = tf2torch_ens3_adv_inc_v3
            model_path = os.path.join(
                base_path, "models_weight", "tf2torch_ens3_adv_inc_v3.npy"
            )
            model = net.KitModel(model_path).to(device)
        elif model_name == "ens4_adv_inception_v3":
            net = tf2torch_ens4_adv_inc_v3
            model_path = os.path.join(
                base_path, "models_weight", "tf2torch_ens4_adv_inc_v3.npy"
            )
            model = net.KitModel(model_path).to(device)
        elif model_name == "ens_adv_inception_resnet_v2":
            net = tf2torch_ens_adv_inc_res_v2
            model_path = os.path.join(
                base_path, "models_weight", "tf2torch_ens_adv_inc_res_v2.npy"
            )
            model = net.KitModel(model_path).to(device)
        else:
            raise AssertionError(f"invalid adversarial model: {model_name}")
    elif any(
        keyword in model_name
        for keyword in [
            "deit",
            "hierarchical",
            "ensemble",
            "T2t",
            "swin",
            "vit",
            "tnt",
            "visformer",
            "pit",
            "cait",
        ]
    ):
        model = create_model(model_name, pretrained=True)
    elif "CLIP" in model_name:
        text_encoder = r"./Checkpoints/bert-base-uncased"
        image_encoder = model_name.split("_")[1]
        model, _, _ = load_model(model_name.split("_")[0], image_encoder, text_encoder)
        model = model.visual
        model.float()
    else:
        model = _load_torchvision_model(model_name, pretrained=pretrained)

    if "inception" in model_name:
        args.delta_size = 299
        args.inputs_size = 299
    else:
        args.delta_size = 224
        args.inputs_size = 224

    model.eval()
    return model.to(device)


def get_model_embeds(
    model,
    images: Optional[torch.Tensor] = None,
    texts: Optional[Union[List[str], torch.Tensor]] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Get image/text embeddings without normalization.
    """
    try:
        tokenizer = model.tokenizer

        if images is not None and isinstance(images, torch.Tensor):
            device = images.device
        elif texts is not None and not isinstance(texts, torch.Tensor):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device("cpu")

        text_embed, image_embed = None, None

        if texts is not None:
            if not isinstance(texts, torch.Tensor):
                text_input = tokenizer(
                    texts,
                    padding="max_length",
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                ).to(device)
                text_output = model.inference_text(text_input)
            else:
                text_output = texts

            text_embed = (
                text_output["text_embed"][:, 0, :].detach()
                if model.name not in ["CLIP"]
                else text_output["text_embed"].flatten(1).detach()
            )

        if images is not None:
            image_output = model.inference_image(images)
            image_embed = (
                image_output["image_embed"][:, 0, :].detach()
                if model.name not in ["CLIP"]
                else image_output["image_embed"].flatten(1).detach()
            )

        return image_embed, text_embed

    except Exception:
        print(images.shape)
        print(texts)
        raise
