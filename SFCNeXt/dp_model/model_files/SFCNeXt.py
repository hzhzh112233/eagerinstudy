import torch
import torch.nn as nn
import torch.nn.functional as F


# 3D ConvNeXt Block
class ConvNeXt3DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True):
        super(ConvNeXt3DBlock, self).__init__()
        self.downsample = downsample
        if downsample:
            self.downsample_layer = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.conv1 = nn.Conv3d(in_channels if not downsample else out_channels, out_channels, kernel_size=5, padding=2, groups=out_channels)
        self.gelu1 = nn.GELU()
        self.conv2 = nn.Conv3d(out_channels, 4 * out_channels, kernel_size=1)
        self.gelu2 = nn.GELU()
        self.conv3 = nn.Conv3d(4 * out_channels, out_channels, kernel_size=1)
        self.norm = nn.LayerNorm([out_channels])

    def forward(self, x):
        if self.downsample:
            x = self.downsample_layer(x)
        identity = x
        x = self.conv1(x)
        x = self.gelu1(x)
        # x = x.permute(0, 2, 3, 4, 1)
        # x = self.norm(x)
        # x = x.permute(0, 4, 1, 2, 3)

        x = self.conv2(x)
        x = self.gelu2(x)
        x = self.conv3(x)
        x = x.permute(0, 2, 3, 4, 1)  # [N, D, H, W, C]
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3)  # [N, C, D, H, W]
        x = x + identity

        return x


# Conformer Block
class ConformerBlock(nn.Module):
    def __init__(self, dim):
        super(ConformerBlock, self).__init__()
        self.ffn1 = FeedForwardModule(dim)
        self.mhsa = MultiHeadSelfAttentionModule(dim)
        self.conv = ConvolutionModule(dim)
        self.ffn2 = FeedForwardModule(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + 0.5*self.ffn1(x)
        x = x + self.mhsa(x)
        x = x + self.conv(x)
        x = x + 0.5*self.ffn2(x)
        x = self.norm(x)
        return x


class FeedForwardModule(nn.Module):
    def __init__(self, dim):
        super(FeedForwardModule, self).__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x


class MultiHeadSelfAttentionModule(nn.Module):
    def __init__(self, dim, num_heads=8):###原本是8
        super(MultiHeadSelfAttentionModule, self).__init__()
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.dim_head ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        x = torch.matmul(attn, v).transpose(1, 2).reshape(batch, seq_len, dim)
        x = self.out_proj(x)
        return x


class ConvolutionModule(nn.Module):
    def __init__(self, dim):
        super(ConvolutionModule, self).__init__()
        self.pointwise_conv1 = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel_size=15, padding=7, groups=dim)
        self.batchnorm = nn.BatchNorm1d(dim)
        self.pointwise_conv2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.pointwise_conv1(x)
        x = nn.GLU(dim=1)(x)
        x = self.depthwise_conv(x)
        x = self.batchnorm(x)
        #x = torch.silu(x)
        x = F.silu(x)
        x = self.pointwise_conv2(x)
        x = x.permute(0, 2, 1)
        return x


# Simple Fully Convolutional Network (SFCNeXt)
class SFCNeXt(nn.Module):
    def __init__(self):
        super(SFCNeXt, self).__init__()
        self.stage1 = ConvNeXt3DBlock(1, 32)
        self.stage2 = ConvNeXt3DBlock(32, 64)
        # self.stage3 = nn.Sequential(
        #     ConvNeXt3DBlock(64, 128),
        #     ConvNeXt3DBlock(128, 128, downsample=False),
        #     ConvNeXt3DBlock(128, 128, downsample=False)
        # )
        self.stage3 = ConvNeXt3DBlock(64, 128)
        self.stage4 = ConvNeXt3DBlock(128, 256)
        self.avg_pool = nn.AvgPool3d([6,7,6])
        self.conformer = ConformerBlock(256)####最优的是3个
        # self.conformer = nn.Sequential(
        #     ConformerBlock(256),
        #     ConformerBlock(256),
        #     ConformerBlock(256)
        # )
        self.sex_mlp = nn.Sequential(
            nn.Linear(1, 18),
            nn.GELU(),
            nn.Linear(18, 32)
        )
        self.final_mlp = nn.Sequential(
            nn.Linear(288, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, brain_image, sex_label):
        out = []
        x = self.stage1(brain_image)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avg_pool(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.conformer(x)
        x = x.mean(dim=1)
        sex_feature = self.sex_mlp(sex_label)# [B, F]
        x = torch.cat([x, sex_feature], dim=1)
        x = self.final_mlp(x)
        out.append(x)
        return out


# 示例输入
brain_image = torch.randn(2, 1, 91, 109, 91)  # 假设输入脑图像尺寸为 (N, C, D, H, W)
sex_label = torch.tensor([[0.], [1.]])  # 假设性别标签为0或1，尺寸为 (N, 1)
#sex_label_expanded = sex_label.view(2, 1, 1, 1, 1)
model = SFCNeXt()
output = model(brain_image, sex_label)
print(output[0].shape)
# print(output.shape)