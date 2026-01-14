import torch
import torch.nn as nn
import torch.nn.functional as F

def position(H, W, is_cuda=True):
    if is_cuda:
        loc_w = torch.linspace(-1.0, 1.0, W).cuda().unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).cuda().unsqueeze(1).repeat(1, W)
    else:
        loc_w = torch.linspace(-1.0, 1.0, W).unsqueeze(0).repeat(H, 1)
        loc_h = torch.linspace(-1.0, 1.0, H).unsqueeze(1).repeat(1, W)
    loc = torch.cat([loc_w.unsqueeze(0), loc_h.unsqueeze(0)], 0).unsqueeze(0)
    return loc

def stride(x, stride):
    b, c, h, w = x.shape
    return x[:, :, ::stride, ::stride]

def init_rate_half(tensor):
    if tensor is not None:
        tensor.data.fill_(0.5)

def init_rate_0(tensor):
    if tensor is not None:
        tensor.data.fill_(0.)

class cnn_att(nn.Module):
    def __init__(self, in_planes, out_planes, in_feat, out_feat, kernel_att=1, head=4, kernel_conv=1, stride=1, dilation=1):
        super(cnn_att, self).__init__()
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.head = head
        self.kernel_att = kernel_att
        self.kernel_conv = kernel_conv
        self.stride = stride
        self.dilation = dilation
        self.rate1 = torch.nn.Parameter(torch.Tensor(1))
        self.rate2 = torch.nn.Parameter(torch.Tensor(1))
        self.head_dim = self.out_planes // self.head

        self.att_scale = nn.Parameter(torch.ones(1))
        self.bn = nn.BatchNorm2d(in_planes)

        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv2 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv3 = nn.Conv2d(in_planes, out_planes, kernel_size=1)
        self.conv_p = nn.Conv2d(2, self.head_dim, kernel_size=1)
        self.act = nn.GELU()

        self.pad_att = nn.ReflectionPad2d((0, 0, 0, 0))
        self.unfold = nn.Unfold(kernel_size=self.kernel_att, padding=0, stride=self.stride)
        self.softmax = torch.nn.Softmax(dim=1)

        self.fc = nn.Conv2d(3 * self.head, self.kernel_conv * self.kernel_conv, kernel_size=1, bias=False)
        self.dep_conv = nn.Conv2d(self.kernel_conv * self.kernel_conv * self.head_dim, out_planes,
                                  kernel_size=self.kernel_conv, bias=True, groups=self.head_dim, padding=1, stride=stride)
        self.mlp1 = nn.Linear(in_planes, out_planes)
        self.mlp2 = nn.Linear(in_feat, out_feat)
        self.layer = nn.Linear(in_feat, out_feat)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.att_scale)
        nn.init.xavier_normal_(self.layer.weight)
        nn.init.xavier_normal_(self.mlp1.weight)
        nn.init.xavier_normal_(self.mlp2.weight)
        kernel = torch.zeros(self.kernel_conv * self.kernel_conv, self.kernel_conv, self.kernel_conv)
        for i in range(self.kernel_conv * self.kernel_conv):
            kernel[i, i // self.kernel_conv, i % self.kernel_conv] = 1.
        kernel = kernel.squeeze(0).repeat(self.out_planes, 1, 1, 1)
        self.dep_conv.weight = nn.Parameter(data=kernel, requires_grad=True)
        self.dep_conv.bias = init_rate_0(self.dep_conv.bias)
        init_rate_half(self.rate1)
        init_rate_half(self.rate2)

    def forward(self, x):
        q, k, v = self.conv1(x), self.conv2(x), self.conv3(x)
        scaling = float(self.head_dim) ** -0.5
        b, c, h, w = q.shape
        h_out, w_out = h // self.stride, w // self.stride

        pe = self.conv_p(position(h, w, x.is_cuda))

        q_att = q.view(b * self.head, self.head_dim, h, w) * scaling
        k_att = k.view(b * self.head, self.head_dim, h, w)
        v_att = v.view(b * self.head, self.head_dim, h, w)
        if self.stride > 1:
            q_att = stride(q_att, self.stride)
            q_pe = stride(pe, self.stride)
        else:
            q_pe = pe

        unfold_k = self.unfold(self.pad_att(k_att)).view(b * self.head, self.head_dim,
                                                         self.kernel_att * self.kernel_att, h_out, w_out)
        unfold_rpe = self.unfold(self.pad_att(pe)).view(1, self.head_dim, self.kernel_att * self.kernel_att, h_out, w_out)

        att = (q_att.unsqueeze(2) * (unfold_k + q_pe.unsqueeze(2) - unfold_rpe)).sum(1)
        att = att * self.att_scale
        att = self.softmax(att)

        out_att = self.unfold(self.pad_att(v_att)).view(b * self.head, self.head_dim, self.kernel_att * self.kernel_att, h_out, w_out)
        out_att = (att.unsqueeze(1) * out_att).sum(2).view(b, self.out_planes, h_out, w_out)

        out_res = self.act(self.mlp1(self.bn(x).transpose(1, 3)).transpose(1, 3))
        out_res1 = F.relu(self.mlp2(out_res))
        out = out_att + out_res
        h = F.relu(self.layer(self.dropout(out)))
        return h + out_res1

class CMP(nn.Module):
    def __init__(self, feat_dim=8):
        super().__init__()
        self.feat_dim = feat_dim
        self.res_fc = nn.Linear(2 * feat_dim, 2 * feat_dim)
        self.att = nn.Sequential(
            nn.Linear(2 * feat_dim, feat_dim),
            nn.Tanh(),
            nn.Linear(feat_dim, 1),
            nn.Softmax(dim=3)
        )

    def forward(self, left_feat, right_feat):
        B, C, H, W = left_feat.shape
        HW = H * W
        x_skip = torch.cat([left_feat, right_feat], dim=1).mean(dim=(2, 3))
        left_flat = left_feat.view(B, C, HW)
        right_flat = right_feat.view(B, C, HW)
        left_exp = left_flat.unsqueeze(3)
        right_exp = right_flat.unsqueeze(2)
        cross_feat = torch.cat([left_exp.expand(-1, -1, -1, HW), right_exp.expand(-1, -1, HW, -1)], dim=1)
        att_input = cross_feat.permute(0, 2, 3, 1)
        att_weights = self.att(att_input).squeeze(-1)
        micro_pool = torch.einsum('bij,bcij->bc', att_weights, left_exp.expand(-1, -1, HW, HW))
        disease_pool = torch.einsum('bij,bcij->bc', att_weights, right_exp.expand(-1, -1, HW, HW))
        return self.res_fc(torch.cat([micro_pool, disease_pool], dim=1)) + x_skip

class CPAN(nn.Module):

    def __init__(self, out_feat=128):
        super().__init__()
        self.layer1 = cnn_att(in_planes=2, out_planes=64, in_feat=1939, out_feat=256)
        self.layer2 = cnn_att(in_planes=64, out_planes=16, in_feat=256, out_feat=8)
        self.cmp = CMP(feat_dim=8)
        self.mlp = nn.Sequential(
            nn.Linear(16, 256),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            nn.GELU(),
            nn.Linear(256, out_feat)
        )

    def forward(self, left, right, feature):
        left_emb = feature[left].unsqueeze(1).unsqueeze(1)
        right_emb = feature[right].unsqueeze(1).unsqueeze(1)
        h = torch.cat([left_emb, right_emb], dim=1)
        h = self.layer1(h)
        h = self.layer2(h)
        h_left = h[:, :8, :, :]
        h_right = h[:, 8:, :, :]
        h_cmp = self.cmp(h_left, h_right)
        return self.mlp(h_cmp)