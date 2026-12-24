import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')


class SpectrumAttentionMixer(nn.Module):
    """频谱注意力混合器"""
    
    def __init__(self, channels):
        super().__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, spec_a, spec_b):
        B, C, H, W = spec_a.shape
        
        spec_a_flat = spec_a.view(B, C, -1)
        spec_b_flat = spec_b.view(B, C, -1)
        
        spec_a_norm = F.normalize(spec_a_flat, dim=-1)
        spec_b_norm = F.normalize(spec_b_flat, dim=-1)
        
        similarity = torch.bmm(spec_a_norm, spec_b_norm.transpose(1, 2))
        channel_score = similarity.mean(dim=-1, keepdim=True).unsqueeze(-1)
        channel_score_expanded = channel_score.expand(-1, -1, H, W)
        
        attention_weight = self.attention_conv(channel_score_expanded)
        output = spec_b * attention_weight + spec_b
        
        return output, attention_weight


class AdaptiveSpectrumMixer(nn.Module):
    """自适应频谱混合器"""
    
    def __init__(self, channels, topk=4):
        super().__init__()
        self.topk = topk
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, spec_a, spec_b):
        B, C, H, W = spec_a.shape
        
        spec_a_flat = spec_a.view(B, C, -1)
        spec_b_flat = spec_b.view(B, C, -1)
        
        spec_a_norm = F.normalize(spec_a_flat, dim=-1)
        spec_b_norm = F.normalize(spec_b_flat, dim=-1)
        
        similarity = torch.bmm(spec_a_norm, spec_b_norm.transpose(1, 2))
        channel_score = similarity.mean(dim=-1)
        
        topk_value, topk_index = torch.topk(channel_score, min(self.topk, C), dim=-1)
        attention_score = torch.softmax(topk_value, dim=-1)
        
        selected_features = []
        for b in range(B):
            selected = spec_a[b, topk_index[b]]
            weights = attention_score[b].unsqueeze(-1).unsqueeze(-1)
            weighted_sum = (selected * weights).sum(dim=0, keepdim=True)
            selected_features.append(weighted_sum)
        
        fusion_feat = torch.cat([spec_b, torch.stack(selected_features, dim=0)], dim=1)
        attention_weight = self.fusion_conv(fusion_feat)
        
        output = spec_b * attention_weight + spec_b
        return output


class FrequencyResidualEnhancer(nn.Module):
    """频率残差增强器"""
    
    def __init__(self, channels):
        super().__init__()
        self.pre_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.real_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.imag_conv = nn.Conv2d(channels, channels, 1, bias=False)
        self.amplitude_enhance = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False)
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        x_base = self.pre_conv(x)
        
        freq_map = torch.fft.rfft2(x_base)
        real_part = freq_map.real
        imag_part = freq_map.imag
        
        amplitude = torch.sqrt(real_part**2 + imag_part**2 + 1e-8)
        amplitude_enhanced = self.amplitude_enhance(amplitude)
        
        real_res = self.real_conv(real_part)
        imag_res = self.imag_conv(imag_part)
        
        enhanced_real = real_part + real_res
        enhanced_imag = imag_part + imag_res
        
        scale_factor = amplitude_enhanced / (amplitude + 1e-8)
        enhanced_real = enhanced_real * scale_factor
        enhanced_imag = enhanced_imag * scale_factor
        
        enhanced_freq = torch.complex(enhanced_real, enhanced_imag)
        output = torch.fft.irfft2(enhanced_freq, s=(H, W))
        
        return output


class ChannelSpectrumSelector(nn.Module):
    """通道频谱选择器"""
    
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        if self.head_dim == 0:
            self.num_heads = 1
            self.head_dim = channels
        
        self.q_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)
        
    def forward(self, spec_a, spec_b):
        B, C, H, W = spec_a.shape
        
        q = self.q_proj(spec_a).view(B, self.num_heads, self.head_dim, -1)
        k = self.k_proj(spec_b).view(B, self.num_heads, self.head_dim, -1)
        v = self.v_proj(spec_b).view(B, self.num_heads, self.head_dim, -1)
        
        attn_scores = torch.matmul(q.transpose(-2, -1), k) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        attn_output = torch.matmul(attn_weights, v.transpose(-2, -1))
        attn_output = attn_output.transpose(-2, -1).reshape(B, C, H, W)
        
        output = self.out_proj(attn_output)
        output = spec_b + output
        
        return output, attn_weights


class DynamicFrequencyTransform(nn.Module):
    """动态频率变换"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.input_proj = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.freq_enhancer = FrequencyResidualEnhancer(in_channels)
        self.channel_selector = ChannelSpectrumSelector(in_channels)
        self.output_proj = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        
    def forward(self, x):
        x_proj = self.input_proj(x)
        freq_enhanced = self.freq_enhancer(x_proj)
        output, attention = self.channel_selector(x_proj, freq_enhanced)
        return self.output_proj(output)


class DynamicFrequency_s(nn.Module):
    """频域增强模块"""
    
    def __init__(self, c2, k=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c1=c2
        # 自动调整 hidden_channels 为4的倍数
        if hidden_channels is None:
            hidden_channels = max(16, c2 // 2)
        if hidden_channels % 4 != 0:
            hidden_channels = ((hidden_channels + 3) // 4) * 4
        
        # 多尺度频率处理
        self.freq_transform1 = DynamicFrequencyTransform(c1, hidden_channels)
        self.freq_transform2 = DynamicFrequencyTransform(hidden_channels, hidden_channels)
        self.freq_transform3 = DynamicFrequencyTransform(hidden_channels, c2)
        
        # 频谱混合器
        self.spectrum_mixer = SpectrumAttentionMixer(hidden_channels)
        self.adaptive_mixer = AdaptiveSpectrumMixer(c2)
        
        # 最终融合
        self.final_conv = nn.Conv2d(c2 * 2, c2, 1, bias=False)
        
        # 快捷连接
        self.shortcut = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        
    def forward(self, x):
        residual = self.shortcut(x)
        
        feat1 = self.freq_transform1(x)
        feat2 = self.freq_transform2(feat1)
        feat2_mixed, _ = self.spectrum_mixer(feat2, feat2)
        feat3 = self.freq_transform3(feat2_mixed)
        feat3_mixed = self.adaptive_mixer(feat3, feat3)
        
        output = self.final_conv(torch.cat([feat3, feat3_mixed], dim=1))
        return output + residual


if __name__ == "__main__":
    print("="*50)
    print("测试 DynamicFrequency_s")
    print("="*50)
    
    # 你的配置
    model = DynamicFrequency_s(36, 128, hidden_channels=60)
    x = torch.randn(2, 36, 32, 32)
    y = model(x)
    
    params = sum(p.numel() for p in model.parameters())
    print(f"输入: {x.shape}")
    print(f"输出: {y.shape}")
    print(f"参数量: {params:,} ({params/1e6:.2f}M)")
    print("="*50)