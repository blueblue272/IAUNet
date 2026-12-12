"""IAU plugin for SINet's video ResNet-50."""
from torch import nn

from models.iau_blocks import IAUBlock
from models.resnet import _ResNet50


class VideoIAU(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.block = IAUBlock(in_dim)

    def forward(self, video):
        frames, attention = self.block(video.transpose(1, 2))
        return frames.transpose(1, 2).contiguous(), attention


class _VideoIAUNet(_ResNet50):
    def forward_layer2(self, x):
        for block in list(self.layer2.children())[:-1]:
            x = block(x)
        x, attention = self.layer2[-1](x)
        return x, (attention,)


def IAUNet(num_classes):
    return _VideoIAUNet(num_classes, ('xent', 'htri', 'infonce'),
                        {1: {}, 2: {3: VideoIAU}, 3: {}, 4: {}})
