""" Shared encoder, independent reconstruction branches, 
    pixel-wise classification head, and EMA teacher.
"""
from copy import deepcopy

import torch
from torch import nn

from .kan import KANLinear


def kan_stack(widths):
    return nn.Sequential(*(KANLinear(a, b) for a, b in zip(widths[:-1], widths[1:])))


class Student(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = kan_stack([channels, 10, 15, 20])
        self.decoder1 = kan_stack([20, 15, 10, channels])
        self.decoder2 = kan_stack([20, 15, 10, channels])
        self.head = KANLinear(20, 1)

    def forward(self, x1, x2):
        z1, z2 = self.encoder(x1), self.encoder(x2)
        rec1, rec2 = self.decoder1(z1), self.decoder2(z2)
        logits = self.head(z1 - z2).squeeze(-1)
        return rec1, rec2, logits


def make_teacher(student):
    teacher = deepcopy(student.encoder)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


@torch.no_grad()
def update_teacher(teacher, student_encoder, update_step, alpha_max=0.99):
    # The alpha value for the first update is 0.5.
    alpha = min(1.0 - 1.0 / (update_step + 1), alpha_max)
    for target, source in zip(teacher.parameters(), student_encoder.parameters()):
        target.mul_(alpha).add_(source, alpha=1.0 - alpha)

