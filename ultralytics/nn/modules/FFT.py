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


class DynamicFrequencyTransform(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.input_proj = nn.Conv2d(in_channels, in_channels, 1)

        self.amplitude_encoder = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, in_channels, 1)
        )

        self.phase_encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, in_channels, 1)
        )

        self.phase_encoder2 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(in_channels, in_channels, 1)
        )

        self.channel_selector = ChannelSpectrumSelector(in_channels)

        self.output_proj = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self,x):

        self.before_dft=x.detach()

        B,C,H,W=x.shape

        x=self.input_proj(x)

        freq_map=torch.fft.rfft2(x)

        amplitude=torch.abs(freq_map)

        phase=torch.angle(freq_map)

        self.vis_amplitude=amplitude.detach()

        amplitude_feat=self.amplitude_encoder(amplitude)

        amplitude_output,_=self.channel_selector(amplitude,amplitude_feat)

        self.vis_amp_out=amplitude_output.detach()

        phase_feat=self.phase_encoder1(phase)

        phase_cat=torch.cat([phase,phase_feat],dim=1)

        phase_output=self.phase_encoder2(phase_cat)

        real_part=amplitude_output*torch.cos(phase_output)

        imag_part=amplitude_output*torch.sin(phase_output)

        complex_map=torch.complex(real_part,imag_part)

        recon=torch.fft.irfft2(complex_map,s=(H,W))

        self.after_dft=recon.detach()

        return self.output_proj(recon)


if __name__ == "__main__":

    x = torch.randn(2, 64, 32, 32)

    model = DynamicFrequencyTransform(64, 32)

    y = model(x)

    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Input Shape :", x.shape)

    print("Output Shape:", y.shape)

    print(f"Total Params      : {total_params:,}")

    print(f"Trainable Params  : {trainable_params:,}")

    print(f"Params (M)        : {total_params / 1e6:.4f} M")