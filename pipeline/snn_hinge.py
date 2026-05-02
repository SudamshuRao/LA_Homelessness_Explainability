# pipeline/snn_hinge.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class SNNHinge(nn.Module):
    def __init__(self, in_channels, num_hinges=6):
        super().__init__()

        self.C = in_channels
        self.K = num_hinges

        # linear term
        self.alpha = nn.Parameter(torch.zeros(self.C))
        self.beta = nn.Parameter(torch.zeros(self.C))

        # hinge params
        self.thresholds = nn.Parameter(torch.rand(self.C, self.K))
        self.weights = nn.Parameter(torch.zeros(self.C, self.K))

        self.global_bias = nn.Parameter(torch.zeros(1))
        self.global_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        B, C, H, W = x.shape

        x_ = x.unsqueeze(2)  # (B, C, 1, H, W)
        t = self.thresholds.view(1, C, self.K, 1, 1)
        w = self.weights.view(1, C, self.K, 1, 1)

        hinge = F.relu(x_ - t)
        hinge_sum = (hinge * w).sum(dim=2)

        g = hinge_sum + self.beta.view(1, C, 1, 1) * x + self.alpha.view(1, C, 1, 1)

        score = g.sum(dim=1, keepdim=True)
        score = self.global_scale * score + self.global_bias

        return score

    @torch.no_grad()
    def additive_logit_parts(self, x):
        B, C, H, W = x.shape

        x_ = x.unsqueeze(2)
        t = self.thresholds.view(1, C, self.K, 1, 1)
        w = self.weights.view(1, C, self.K, 1, 1)

        hinge = F.relu(x_ - t)
        hinge_sum = (hinge * w).sum(dim=2)

        parts = hinge_sum + self.beta.view(1, C, 1, 1) * x + self.alpha.view(1, C, 1, 1)

        logits = parts.sum(dim=1, keepdim=True)
        logits_affined = self.global_scale * logits + self.global_bias

        return logits, parts, logits_affined