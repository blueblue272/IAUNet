"""IAUnet with the same ResNet-50 and BN neck as the Simple-ReID IANet."""
from torch import nn

from models.ResNet import ResNet50
from models.iau_blocks import IAUBlock


class IAUNet(ResNet50):
    def __init__(self, res4_stride=1, pretrained=True):
        super().__init__(res4_stride=res4_stride, pretrained=pretrained)
        self.iau = nn.ModuleDict({"5": IAUBlock(512), "6": IAUBlock(1024)})

    def forward(self, images):
        features = images
        attention = []
        for index, layer in enumerate(self.base):
            features = layer(features)
            stage = str(index)
            if stage in self.iau:
                features, logits = self.iau[stage](features[:, None])
                features = features[:, 0]
                attention.append(logits)
        embeddings = self.bn(features.mean(dim=(2, 3)))
        return (embeddings, attention) if self.training else embeddings
