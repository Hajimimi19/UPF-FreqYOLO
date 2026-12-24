import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

def phase_reconstruction(x):
    fft_map = torch.fft.fft2(x)
    phase_only = torch.exp(1j * torch.angle(fft_map))
    recon = torch.fft.ifft2(phase_only)
    return recon.real


class SpectrumAttentionMixer(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channel_expand = nn.Conv2d(1, channels, kernel_size=1)

    def forward(self, spec_a, spec_b):

        B, C, H, W = spec_a.shape

        spec_a_flat = spec_a.view(B, C, -1)
        spec_b_flat = spec_b.view(B, C, -1)

        spec_a_norm = F.normalize(spec_a_flat, dim=-1)
        spec_b_norm = F.normalize(spec_b_flat, dim=-1)

        similarity = torch.bmm(spec_a_norm, spec_b_norm.transpose(1, 2))

        channel_score = similarity.mean(dim=-1)

        best_index = torch.argmax(channel_score, dim=-1)

        selected_feat = torch.stack([spec_a[b, best_index[b]] for b in range(B)], dim=0).unsqueeze(1)

        attention_weight = torch.sigmoid(self.channel_expand(selected_feat))

        output = spec_b * attention_weight + spec_b

        return output, attention_weight


class AdaptiveSpectrumMixer(nn.Module):

    def __init__(self, channels, topk=4):
        super().__init__()

        self.topk = topk

        self.spatial_mapper = nn.Conv2d(1, channels, kernel_size=1)

    def forward(self, spec_a, spec_b):

        B, C, H, W = spec_a.shape

        spec_a_flat = spec_a.view(B, C, -1)
        spec_b_flat = spec_b.view(B, C, -1)

        spec_a_norm = F.normalize(spec_a_flat, dim=-1)
        spec_b_norm = F.normalize(spec_b_flat, dim=-1)

        similarity = torch.bmm(spec_a_norm, spec_b_norm.transpose(1, 2))

        channel_score = similarity.mean(dim=-1)

        topk_value, topk_index = torch.topk(channel_score, self.topk, dim=-1)

        attention_score = torch.softmax(topk_value, dim=-1)

        selected_feat = torch.stack([spec_a[b, topk_index[b]] for b in range(B)], dim=0)

        attention_score = attention_score.unsqueeze(-1).unsqueeze(-1)

        fusion_feat = (selected_feat * attention_score).sum(dim=1, keepdim=True)

        spatial_weight = torch.sigmoid(self.spatial_mapper(fusion_feat))

        output = spec_b * spatial_weight + spec_b

        return output


class FrequencyResidualEnhancer(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.pre_conv = nn.Conv2d(channels, channels, 1)

        self.amplitude_branch = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        self.phase_branch = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1)
        )

        self.amplitude_fusion = AdaptiveSpectrumMixer(channels)

    def forward(self, x):

        B, C, H, W = x.shape

        x_base = self.pre_conv(x)

        freq_map = torch.fft.rfft2(x_base)

        amplitude = torch.abs(freq_map)

        phase = torch.angle(freq_map)

        phase_feat = phase_reconstruction(x_base)

        phase_freq = torch.fft.rfft2(phase_feat)

        amplitude_phase = torch.abs(phase_freq)

        phase_phase = torch.angle(phase_freq)

        amplitude_input = torch.cat([amplitude, amplitude_phase], dim=1)

        amplitude_enhance = self.amplitude_branch(amplitude_input)

        amplitude_output = self.amplitude_fusion(amplitude, amplitude_enhance)

        phase_input = torch.cat([phase, phase_phase], dim=1)

        phase_output = self.phase_branch(phase_input)

        real_part = amplitude_output * torch.cos(phase_output)

        imag_part = amplitude_output * torch.sin(phase_output)

        complex_map = torch.complex(real_part, imag_part)

        output = torch.fft.irfft2(complex_map, s=(H, W))

        return output


class ChannelSpectrumSelector(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.expand_layer = nn.Conv2d(1, channels, kernel_size=1)

    def forward(self, spec_a, spec_b):

        B, C, H, W = spec_a.shape

        spec_a_flat = spec_a.view(B, C, -1)

        spec_b_flat = spec_b.view(B, C, -1)

        spec_a_norm = F.normalize(spec_a_flat, dim=-1)

        spec_b_norm = F.normalize(spec_b_flat, dim=-1)

        similarity = torch.bmm(spec_a_norm, spec_b_norm.transpose(1, 2))

        channel_score = similarity.mean(dim=-1)

        best_index = torch.argmax(channel_score, dim=-1)

        selected_feat = torch.stack([spec_a[b, best_index[b]] for b in range(B)], dim=0).unsqueeze(1)

        attention_weight = torch.sigmoid(self.expand_layer(selected_feat))

        output = spec_b * attention_weight + spec_b

        return output, attention_weight


import torch
import torch.nn as nn

class DynamicFrequencyTransform_s(nn.Module):
    def __init__(self, c1, c2, k=1, shortcut=True, g=1, e=0.5):
        """
        动态频率变换模块 - YOLO兼容版本
        
        参数:
            c1: 输入通道数 (YOLO中的通道数)
            c2: 输出通道数
            k: 卷积核大小 (此处固定为1，保持与原设计一致)
            shortcut: 是否使用残差连接
            g: 分组卷积数
            e: 扩展比例
        """
        super().__init__()
        
        # 计算中间通道数（保持与原设计一致或使用YOLO的扩展策略）
        self.c = int(c2 * e)  # 中间通道数
        self.c1 = c1
        self.c2 = c2
        self.shortcut = shortcut
        
        # 输入投影
        self.input_proj = nn.Conv2d(c1, self.c, 1, 1, 0)
        
        # 振幅编码器
        self.amplitude_encoder = nn.Sequential(
            nn.Conv2d(self.c, self.c, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.c, self.c, 1, 1, 0)
        )
        
        # 相位编码器1
        self.phase_encoder1 = nn.Sequential(
            nn.Conv2d(self.c, self.c, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.c, self.c, 1, 1, 0)
        )
        
        # 相位编码器2
        self.phase_encoder2 = nn.Sequential(
            nn.Conv2d(self.c * 2, self.c, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.c, self.c, 1, 1, 0)
        )
        
        # 通道选择器 (需要定义ChannelSpectrumSelector)
        self.channel_selector = ChannelSpectrumSelector(self.c)
        
        # 输出投影
        self.output_proj = nn.Conv2d(self.c, c2, 1, 1, 0)
        
        # 批归一化（可选，用于稳定训练）
        self.bn = nn.BatchNorm2d(c2) if c2 > 0 else nn.Identity()
        
    def forward(self, x):
        """前向传播"""
        # 保存输入用于残差连接
        identity = x
        
        B, C, H, W = x.shape
        
        # 输入投影
        x = self.input_proj(x)
        
        # 频域变换
        freq_map = torch.fft.rfft2(x)
        amplitude = torch.abs(freq_map)
        phase = torch.angle(freq_map)
        
        # 振幅处理
        amplitude_feat = self.amplitude_encoder(amplitude)
        amplitude_output, _ = self.channel_selector(amplitude, amplitude_feat)
        
        # 相位处理
        phase_feat = self.phase_encoder1(phase)
        phase_cat = torch.cat([phase, phase_feat], dim=1)
        phase_output = self.phase_encoder2(phase_cat)
        
        # 重建复数谱
        real_part = amplitude_output * torch.cos(phase_output)
        imag_part = amplitude_output * torch.sin(phase_output)
        complex_map = torch.complex(real_part, imag_part)
        
        # 逆FFT
        recon = torch.fft.irfft2(complex_map, s=(H, W))
        
        # 输出投影
        out = self.output_proj(recon)
        out = self.bn(out)
        
        # 残差连接（如果输入输出通道匹配且启用shortcut）
        if self.shortcut and self.c1 == self.c2:
            out = out + identity
        
        return out


# ============ 使用示例 ============
if __name__ == "__main__":
    # 测试模块
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 测试基础DFT模块
    model = DynamicFrequencyTransform_s(64, 128).to(device)
    x = torch.randn(2, 64, 32, 32).to(device)
    y = model(x)
    print(f"Input shape: {x.shape}, Output shape: {y.shape}")
    

