import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

class DWC(nn.Module):
    def __init__(self, feat_dim=1939):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1))  # 可学习缩放因子
        self.beta = nn.Parameter(torch.zeros(1))  # 可学习偏移量
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, adj, x):
        gate_val = self.gate(x).squeeze()  # [N]
        calibrated_adj = self.alpha * adj * gate_val.unsqueeze(1) + self.beta
        return torch.clamp(calibrated_adj, 0, 1)
class GCN(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GCN, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.eps = nn.Parameter(torch.FloatTensor(1))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 0.95 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        stdv_eps = 0.21 / math.sqrt(self.eps.size(0))
        nn.init.constant_(self.eps, stdv_eps)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, adj,x):
        v = (self.eps ) *torch.diag(adj)
        mask = torch.diag(torch.ones_like(v))
        adj = mask*torch.diag(v) + (1. - mask)*adj
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
            + str(self.in_features) + ' -> ' \
            + str(self.out_features) + ')'

class DWGCN(nn.Module):
    def __init__(self, in_feat, hidden_feat, out_feat, dropout):
        super(DWGCN, self).__init__()
        self.dwc = DWC(feat_dim=in_feat)
        self.gc1 = GCN(in_feat, hidden_feat)
        self.gc2 = GCN(hidden_feat, out_feat)
        self.dropout = dropout
        self.fc = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5)
            )
        self.fc1 = nn.Sequential(
            nn.Linear(1939, 128),
            nn.Dropout(0.5),
            nn.Linear(128, 16),
            nn.Dropout(0.5),
            nn.Linear(16, 1)
            )
        self.fc2 = nn.Sequential(
            nn.Linear(1939, 128),
            nn.Dropout(0.5),
            nn.Linear(128, 16),
            nn.Dropout(0.5),
            nn.Linear(16, 1)
            )
        self.fea_fc = nn.Sequential(
            nn.Linear(3878, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
            )
        self.gnn_fc = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
            )
        self.reset_parameters()
    def reset_parameters(self):
        nn.init.xavier_normal_(self.fc[0].weight, nn.init.calculate_gain('relu'))
        # nn.init.xavier_normal_(self.fc[3].weight, nn.init.calculate_gain('relu'))
        # nn.init.xavier_normal_(self.fc[3].weight)
        nn.init.xavier_normal_(self.fc1[0].weight)
        nn.init.xavier_normal_(self.fc1[2].weight)
        nn.init.xavier_normal_(self.fc1[4].weight)
        nn.init.xavier_normal_(self.fc2[0].weight)
        nn.init.xavier_normal_(self.fc2[2].weight)
        nn.init.xavier_normal_(self.fc2[4].weight)
        nn.init.xavier_normal_(self.fea_fc[0].weight, nn.init.calculate_gain('relu'))
        nn.init.xavier_normal_(self.gnn_fc[0].weight, nn.init.calculate_gain('relu'))

    def forward(self, left, right, adj, x):

        A = self.fc1(x)
        B = self.fc2(x)
        attr_matrix = torch.sigmoid(A + B.T)
        x1 = F.relu(self.gc1(adj, x))  # 第一层
        x1 = F.dropout(x1, self.dropout, training=self.training)
        x2 = self.gc2(adj, x1)
        emb_fea = self.fea_fc(torch.cat([x[left], x[right]], dim=1))
        emb_gnn = self.gnn_fc(torch.cat([
            torch.cat([x1[left], x2[right]], dim=1),
            torch.cat([x2[left], x1[right]], dim=1)
        ], dim=1))
        return self.fc(torch.cat([emb_fea, emb_gnn], dim=1))