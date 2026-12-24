import torch
from torch import nn
from torch.nn import functional as F


class KANLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # There are five equal-length intervals, and the spline order is 1.
        self.register_buffer("knots", torch.linspace(-5, 5, 6))
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, 6))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_normal_(self.base_weight)
        with torch.no_grad():
            #The basis matrix of first-order B-splines evaluated at the knots is the identity matrix,
            #so the interpolation coefficients are simply the corresponding values at the knots.
            values = (torch.rand(6, in_features, out_features) - 0.5) * 0.1 / 5
            self.spline_weight.copy_(values.permute(2, 1, 0))
        nn.init.xavier_normal_(self.spline_scaler)

    def forward(self, x):
        base = F.linear(F.selu(x), self.base_weight)
        """"Knot spacing is 2. 
        The triangular basis functions of first-order B-splines are equivalent to those obtained through the recursive formulation."""
        distance = (x.unsqueeze(-1) - self.knots).abs()
        bases = distance.mul_(-0.5).add_(1.0).relu_()
        weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        return base + F.linear(bases.flatten(1), weight.flatten(1))
