"""Modelos del Módulo 2: CNN desde cero (referencia Parte A) y Transfer Learning (Parte B)."""
import torch
import torch.nn as nn
from torchvision import models


class CNNCero(nn.Module):
    """Red convolucional diseñada desde cero con bloques Conv-BN-ReLU-MaxPool."""

    def __init__(self, n_clases=5, canales_base=32, n_bloques=4, dropout=0.3):
        super().__init__()
        capas = []
        in_ch = 3
        ch = canales_base
        for _ in range(n_bloques):
            capas.extend([
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_ch = ch
            ch = min(ch * 2, 256)
        self.features = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, max(64, in_ch // 2)),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(64, in_ch // 2), n_clases),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class TransferModel(nn.Module):
    """Red preentrenada en ImageNet con ajuste fino (Transfer Learning) y cabeza personalizada."""

    def __init__(self, backbone="resnet18", n_clases=5, unfreeze_blocks=2, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
            self._grupos = [
                [net.conv1, net.bn1],
                [net.layer1],
                [net.layer2],
                [net.layer3],
                [net.layer4],
            ]
            self.target_layer = net.layer4[-1]
        elif backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            in_features = net.classifier[0].in_features
            net.classifier = nn.Identity()
            self.backbone = net
            feats = list(net.features)
            self._grupos = [feats[:4], feats[4:7], feats[7:10], feats[10:]]
            self.target_layer = net.features[-1]
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            net.classifier = nn.Identity()
            self.backbone = net
            feats = list(net.features)
            self._grupos = [feats[:3], feats[3:5], feats[5:7], feats[7:]]
            self.target_layer = net.features[-1]
        else:
            raise ValueError(f"Backbone no soportado: {backbone}")

        # Congelar / descongelar bloques desde el final
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_blocks == -1:
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif unfreeze_blocks > 0:
            for grupo in self._grupos[-unfreeze_blocks:]:
                for mod in grupo:
                    for p in mod.parameters():
                        p.requires_grad = True

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_clases),
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(feat)

    def grupos_parametros(self, lr_backbone, lr_head):
        """Devuelve grupos de parámetros con tasa de aprendizaje diferencial."""
        params_bb = [p for p in self.backbone.parameters() if p.requires_grad]
        params_hd = [p for p in self.head.parameters() if p.requires_grad]
        grupos = []
        if params_bb:
            grupos.append({"params": params_bb, "lr": lr_backbone})
        grupos.append({"params": params_hd, "lr": lr_head})
        return grupos


def contar_parametros(model):
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    totales = sum(p.numel() for p in model.parameters())
    return entrenables, totales


def crear_modelo(familia: str, cfg: dict, n_clases: int = 5, pretrained: bool = True):
    if familia == "cnn":
        return CNNCero(
            n_clases=n_clases,
            canales_base=cfg["canales_base"],
            n_bloques=cfg["n_bloques"],
            dropout=cfg["dropout"],
        )
    if familia == "transfer":
        return TransferModel(
            backbone=cfg["backbone"],
            n_clases=n_clases,
            unfreeze_blocks=cfg["unfreeze_blocks"],
            dropout=cfg["dropout"],
            pretrained=pretrained,
        )
    raise ValueError(f"Familia desconocida: {familia}")
