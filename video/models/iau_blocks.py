"""Spatial-temporal and channel interaction-aggregation-update blocks."""
import torch
from torch import nn
from torch.nn import functional as F


class CIAU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.update = nn.Conv2d(channels, channels, 1)
        self.norm = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.norm.weight)

    def forward(self, frames):
        batch, steps, channels, height, width = frames.shape
        maps = frames.reshape(batch, steps * channels, height * width)
        # Equivalent to row-wise softmax(Q @ K.T) @ V, without the usual scale.
        tokens = maps.contiguous()
        context = F.scaled_dot_product_attention(
            tokens[:, None], tokens[:, None], tokens[:, None], scale=1.0
        ).squeeze(1).reshape(batch * steps, channels, height, width)
        return frames + self.norm(self.update(context)).reshape_as(frames)


class STIAU(nn.Module):
    def __init__(self, channels, parts=4):
        super().__init__()
        self.parts = parts
        self.attention = nn.Conv2d(channels, parts, 1)
        self.relation = nn.Linear(2 * channels, 1, bias=False)
        self.part_update = nn.Linear(2 * channels, channels, bias=False)
        self.frame_update = nn.Linear(2 * channels, channels, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.norm.weight)

    def forward(self, frames):
        batch, steps, channels, height, width = frames.shape
        logits = self.attention(frames.flatten(0, 1)).reshape(
            batch, steps, self.parts, height, width)
        parts = torch.einsum("btnhw,btchw->btnc", logits.sigmoid(), frames) / (height * width)
        parts = parts.flatten(1, 2)
        global_feature = frames.mean(dim=(1, 3, 4))
        nodes = steps * self.parts
        difference = (parts[:, :, None] - parts[:, None, :]).abs()
        global_pairs = global_feature[:, None, None].expand(-1, nodes, nodes, -1)
        relations = self.relation(torch.cat((difference, global_pairs), dim=-1)).squeeze(-1)
        index = torch.arange(nodes, device=frames.device)
        time_ids, part_ids = index // self.parts, index % self.parts
        connected = ((time_ids[:, None] == time_ids[None, :])
                     | (part_ids[:, None] == part_ids[None, :]))
        connected &= index[:, None] != index[None, :]
        weights = relations.masked_fill(~connected, -torch.inf).softmax(dim=-1)
        context = weights.bmm(parts)
        updated = self.part_update(torch.cat((parts, context), dim=-1))
        frame_features = updated.reshape(batch, steps, self.parts, channels).mean(dim=2)
        global_frames = global_feature[:, None].expand(-1, steps, -1)
        update = self.frame_update(torch.cat((frame_features, global_frames), dim=-1))
        broadcast = update.reshape(batch * steps, channels, 1, 1).expand(-1, -1, height, width)
        return frames + self.norm(broadcast).reshape_as(frames), logits


class IAUBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = CIAU(channels)
        self.spatial_temporal = STIAU(channels)

    def forward(self, frames):
        return self.spatial_temporal(self.channel(frames))


def part_loss(attention, masks):
    """Resize indexed masks before expanding the four supervised part channels."""
    if masks.ndim == 3:
        masks = masks[:, None]
    height, width = masks.shape[-2:]
    classes = torch.arange(1, 5, device=masks.device)[None, None, :, None, None]
    losses = []
    for logits in attention:
        rows, cols = logits.shape[-2:]
        row_ids = torch.arange(rows, device=masks.device) * height // rows
        col_ids = torch.arange(cols, device=masks.device) * width // cols
        resized = masks[..., row_ids[:, None], col_ids[None, :]]
        target = resized.unsqueeze(2).eq(classes).to(dtype=logits.dtype)
        losses.append(F.binary_cross_entropy_with_logits(logits, target))
    return torch.stack(losses).mean()

