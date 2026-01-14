import torch
import torch.nn as nn
from .DWGCN import DWGCN
from .CPAN import CPAN


class model(nn.Module):
    def __init__(self, in_feat, hidden_feat, out_feat, dropout):
        super().__init__()
        self.layer1 = DWGCN(in_feat, hidden_feat, out_feat, dropout)
        self.layer2 = CPAN()
        self.dynamic_kernel = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_normal_(self.dynamic_kernel[0].weight, nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.dynamic_kernel[2].weight)
        nn.init.xavier_normal_(self.fc[0].weight, nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.fc[3].weight)

    def forward(self, left, right, adj, feature):
        h1 = self.layer1(left, right, adj, feature)
        h2 = self.layer2(left, right, feature)
        combined_feat = torch.cat([h1, h2], dim=1)
        weight = torch.sigmoid(self.dynamic_kernel(combined_feat))
        fused_feat = weight * h1 + (1 - weight) * h2
        out = self.fc(fused_feat)
        return out