import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ChannelAttention(nn.Module):
    """轻量级通道注意力模块"""

    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return self.sigmoid(out).view(b, c, 1, 1)


class AdaptiveConvBlock(nn.Module):
    """自适应卷积块，使用BatchNorm替代LayerNorm"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)  # 改为BatchNorm2d
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.attn = ChannelAttention(out_channels)
        self.dw_conv = nn.Conv2d(out_channels, out_channels, 3,
                                padding=1, groups=out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.conv1(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.conv2(x)
        x = self.attn(x) * x
        x = self.dw_conv(x)
        return F.gelu(x + shortcut)


class TransformerEncoderLayer(nn.Module):
    """轻量级Transformer编码层"""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        return x


class SubNetwork(nn.Module):
    """单个子网络结构"""

    def __init__(self, in_channels):
        super().__init__()
        self.stem = nn.Sequential(
            AdaptiveConvBlock(in_channels, 64),
            AdaptiveConvBlock(64, 128)
        )
        self.transformer = TransformerEncoderLayer(128)
        self.head = nn.Sequential(
            AdaptiveConvBlock(128, 64),
            nn.Conv2d(64, 2, 1)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.transformer(x)
        return self.head(x)


class ParallelNetworks(nn.Module):
    """并行网络组"""

    def __init__(self, num_groups):
        super().__init__()
        in_channels = num_groups * 2
        self.num_groups = num_groups
        self.networks = nn.ModuleList([
            SubNetwork(in_channels) for _ in range(num_groups)
        ])

    def forward(self, group_inputs):
        """
        输入: group_inputs - 包含多个输入张量的列表，每个形状为[B, M, K, K]
        输出: 包含多个输出张量的列表，每个形状为[B, 2, K, K]
        """
        assert len(group_inputs) == self.num_groups
        return [net(x) for net, x in zip(self.networks, group_inputs)]


def generate_stationary_target(L, K, batch_size, device):
    """生成目标张量"""
    benchmark = torch.zeros(batch_size, K, K, L * 2).float().to(device)
    benchmark[:, :, :, ::2] = torch.unsqueeze(torch.eye(K, dtype=benchmark.dtype), dim=-1).to(device)
    return benchmark


def team_stationary_loss(group_inputs, group_outputs, group_basics, target, original_loss=False):
    """计算团队平稳损失"""
    group_inputs = [torch.view_as_complex(rearrange(group_input, 'b c l h w -> b h (l w) c').contiguous()) for group_input in group_inputs]
    output_tensor = torch.cat([torch.view_as_complex(rearrange(group_output, 'b c h w -> b h w c').contiguous()) for group_output in group_outputs], dim=1)
    group_basics = [torch.view_as_complex(rearrange(group_basic, 'b c h w -> b h w c').contiguous()) for group_basic in
                    group_basics]
    group_outputs = [torch.view_as_complex(rearrange(group_output, 'b c h w -> b h w c').contiguous()) for group_output
                     in group_outputs]
    products = torch.cat([torch.view_as_real(group_input @ output_tensor) for group_input in group_inputs], dim=-1)
    ridge = sum([(torch.view_as_real(group_basic @ group_output)).pow(2).sum(dim=(1, 3)) for group_basic, group_output in zip(group_basics, group_outputs)])
    if original_loss:
        channel_num = int(products.shape[-1]/2)
        products_real = products[:, :, :, [2*i for i in range(channel_num)]].sum(dim=3)
        products_imag = products[:, :, :, [2*i+1 for i in range(channel_num)]].sum(dim=3)
        target_real = target[:, :, :, [2*i for i in range(channel_num)]].sum(dim=3)
        target_imag = target[:, :, :, [2*i+1 for i in range(channel_num)]].sum(dim=3)
        return F.mse_loss(products_real/channel_num, target_real/channel_num) + F.mse_loss(products_imag/channel_num, target_imag/channel_num), ridge.mean()
    else:
        return F.mse_loss(products, target), ridge.mean()


def get_object_mse_ridge(group_inputs, group_outputs, group_basics):
    """计算目标函数损失"""
    group_inputs = [torch.view_as_complex(rearrange(group_input, 'b c h w -> b h w c').contiguous()) for group_input in group_inputs]
    group_outputs = [torch.view_as_complex(rearrange(group_output, 'b c h w -> b h w c').contiguous()) for group_output in group_outputs]
    group_basics = [torch.view_as_complex(rearrange(group_basic, 'b c h w -> b h w c').contiguous()) for group_basic in group_basics]
    ridge = sum([(torch.view_as_real(group_basic @ group_output)).pow(2).sum(dim=(1, 3)) for group_basic, group_output in zip(group_basics, group_outputs)])
    product = sum([group_input @ group_output for group_input, group_output in zip(group_inputs, group_outputs)])
    return (torch.view_as_real(product - torch.eye(product.shape[1], dtype=product.dtype).to(product.device))).pow(2).sum(dim=(1, 3)).mean(dim=0), ridge.mean(dim=0)


def cost(mse, ridge, sigma):
    return mse + sigma * ridge
