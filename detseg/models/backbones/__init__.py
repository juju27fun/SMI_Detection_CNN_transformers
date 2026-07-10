from detseg.models.backbones.base import Backbone1D
from detseg.models.backbones.conv1d_gap_backbone import Conv1DGAPBackbone
from detseg.models.backbones.convnext1d import ConvNeXt1DBackbone
from detseg.models.backbones.fcn1d import FCN1DBackbone
from detseg.models.backbones.inception1d_backbone import InceptionTime1DBackbone
from detseg.models.backbones.moment_official import MomentOfficialBackbone1D
from detseg.models.backbones.patchtst1d import PatchTST1DBackbone
from detseg.models.backbones.patchtst_pretrained import PatchTSTPretrained1DBackbone
from detseg.models.backbones.resnet1d_backbone import ResNet1DBackbone
from detseg.models.backbones.swin1d import Swin1DBackbone
from detseg.models.backbones.tcn1d import TCN1DBackbone

__all__ = [
    "Backbone1D",
    "FCN1DBackbone",
    "ResNet1DBackbone",
    "InceptionTime1DBackbone",
    "TCN1DBackbone",
    "Conv1DGAPBackbone",
    "Swin1DBackbone",
    "ConvNeXt1DBackbone",
    "PatchTST1DBackbone",
    "PatchTSTPretrained1DBackbone",
    "MomentOfficialBackbone1D",
]
