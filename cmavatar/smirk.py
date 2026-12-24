"""Trainable expression branch of SMIRK, as used in HRAvatar."""

import torch
from torch import nn
from torch.nn import functional as F


class ExpressionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        import timm

        self.encoder = timm.create_model(
            "tf_mobilenetv3_large_minimal_100", pretrained=False, features_only=True
        )
        self.expression_layers = nn.Sequential(nn.Linear(self.encoder.feature_info[-1]["num_chs"], 55))

    def forward(self, image):
        feature = self.encoder(image)[-1]
        values = self.expression_layers(F.adaptive_avg_pool2d(feature, (1, 1)).flatten(1))
        jaw = torch.cat((F.relu(values[:, 52:53]), values[:, 53:55].clamp(-0.2, 0.2)), -1)
        return torch.cat((values[:, :50], jaw, values[:, 50:52].clamp(0, 1)), -1)


class SMIRK(nn.Module):
    def __init__(self, pretrained_path=None):
        super().__init__()
        self.expression_encoder = ExpressionEncoder()
        if pretrained_path is not None:
            weights = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            prefix = "smirk_encoder.expression_encoder."
            self.expression_encoder.load_state_dict(
                {key.split(prefix, 1)[1]: val for key, val in weights.items() if prefix in key}
            )
        # Single-image batch statistics must match training even when rendering the export.
        for layer in self.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.train()
                layer.track_running_stats = False

    def forward(self, image):
        return self.expression_encoder(image)
