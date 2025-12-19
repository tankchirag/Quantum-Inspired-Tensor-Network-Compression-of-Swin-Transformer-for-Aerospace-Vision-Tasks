import torch.nn as nn
import timm
from models.tt_linear import TTLinear


def replace_mlp_with_tt(model, tt_rank=8):
    """
    Replace Swin MLP Linear layers with TTLinear
    """

    replaced = 0

    for name, module in model.named_modules():
        if module.__class__.__name__ == "Mlp":
            in_features = module.fc1.in_features
            hidden_features = module.fc1.out_features
            out_features = module.fc2.out_features

            module.fc1 = TTLinear(
                in_features=in_features,
                out_features=hidden_features,
                tt_rank=tt_rank
            )

            module.fc2 = TTLinear(
                in_features=hidden_features,
                out_features=out_features,
                tt_rank=tt_rank
            )

            replaced += 2

    print(f"Replaced {replaced} Linear layers with TTLinear")
    return model


def create_swin_tt(num_classes=10, tt_rank=8, pretrained=True):
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=pretrained,
        num_classes=num_classes
    )

    model = replace_mlp_with_tt(model, tt_rank=tt_rank)
    return model
