# -*- coding: utf-8 -*-
"""Lazy model registry.

Only imports the requested architecture.  This avoids importing optional
dependencies such as inplace_abn for architectures that are not used.
"""


def get_model(model, url=None, n_classes=19, pretrained=True):
    if model == 'DFANet':
        from .dfanet import DFANet
        net = DFANet(num_classes=n_classes)
    elif model == 'UNet':
        from .unet import UNet
        net = UNet(n_classes=n_classes)
    elif model == 'DANet':
        from .danet import DANet
        net = DANet(n_classes=n_classes)
    elif model == 'DABNet':
        from .dabnet import DABNet
        net = DABNet(classes=n_classes)
    elif model == 'CE2P':
        from .ce2p import CE2P
        net = CE2P(num_classes=n_classes, url=url, pretrained=pretrained)
    elif model == 'FaceParseNet18':
        from .parsenet18 import FaceParseNet18
        net = FaceParseNet18(num_classes=n_classes, pretrained=pretrained)
    elif model == 'FaceParseNet34':
        from .parsenet18 import FaceParseNet34
        net = FaceParseNet34(num_classes=n_classes, pretrained=pretrained)
    elif model == 'FaceParseNet50':
        from .parsenet50 import FaceParseNet50
        net = FaceParseNet50(num_classes=n_classes, pretrained=pretrained)
    elif model == 'FaceParseNet101':
        from .parsenet50 import FaceParseNet101
        net = FaceParseNet101(num_classes=n_classes, pretrained=pretrained)
    elif model == 'EHANet18':
        from .ehanet import EHANet18
        net = EHANet18(num_classes=n_classes, pretrained=pretrained)
    else:
        raise ValueError("No corresponding model was found...")
    return net
