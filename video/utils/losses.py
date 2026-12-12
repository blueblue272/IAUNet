import torch
from torch import nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """Triplet loss with hard positive/negative mining.
    Reference:
    Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.
    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/loss/triplet.py.
    Args:
        margin (float): margin for triplet.
    """

    def __init__(self, margin=0.3, distance='cosine'):
        super(TripletLoss, self).__init__()
        if distance not in ['euclidean', 'cosine']:
            raise KeyError("Unsupported distance: {}".format(distance))
        self.distance = distance
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, input, target):
        """
        :param input: feature matrix with shape (batch_size, feat_dim)
        :param target:  ground truth labels with shape (batch_size)
        :return:
        """
        n = input.size(0)
        # Compute pairwise distance, replace by the official when merged
        if self.distance == 'cosine':
            input = F.normalize(input, dim=-1)
            dist = - torch.matmul(input, input.t())
        else:
            raise NotImplementedError

        # For each anchor, find the hardest positive and negative
        mask = target.expand(n, n).eq(target.expand(n, n).t()).float()
        dist_ap, _ = torch.topk(dist*mask - (1-mask), dim=-1, k=1)
        dist_an, _ = torch.topk(dist*(1-mask) + mask, dim=-1, k=1, largest=False)


        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss


class InfoNce(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""

    def __init__(self,
                 temperature=0.07,
                 num_instance=4):

        super(InfoNce, self).__init__()
        self.temperature = temperature
        self.ni = num_instance

    def forward(self, features):
        """
        :param features: (B, C, T)
        :param labels: (B)
        :return:
        """
        b, c, t = features.shape
        if t == 8:
            features = features.reshape(b, c, 2, 4).transpose(1, 2).reshape(b*2, c, 4)
            b, c, t = features.shape

        ni = self.ni
        features = features.reshape(b//ni, ni, c, t).permute(0, 3, 1, 2).reshape(b//ni, t*ni, c)
        features = F.normalize(features, dim=-1)
        labels = torch.arange(t, device=features.device).reshape(t, 1).repeat(1, ni).reshape(t*ni, 1)
        # (t*ni, t*ni)
        mask = torch.eq(labels.view(-1, 1), labels.view(1, -1)).float()  # (t*ni, t*ni)
        mask_pos = (1 - torch.eye(t*ni, device=features.device))
        mask_pos = (mask * mask_pos).unsqueeze(0)

        # (b//ni, t*ni, t*ni)
        cos = torch.matmul(features, features.transpose(-1, -2))

        logits = torch.div(cos, self.temperature)
        exp_neg_logits = (logits.exp() * (1-mask)).sum(dim=-1, keepdim=True)

        log_prob = logits - torch.log(exp_neg_logits + logits.exp())
        loss = (log_prob * mask_pos).sum() / (mask_pos.sum())
        loss = - loss
        return loss
