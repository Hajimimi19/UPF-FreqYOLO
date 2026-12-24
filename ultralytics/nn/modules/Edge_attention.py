import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdgeExtractor(nn.Module):
    """使用Sobel算子提取图像边缘特征 - 支持多通道输入"""
    
    def __init__(self):
        super().__init__()
        # 定义Sobel算子的x和y方向卷积核
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        # 注册为buffer（非可训练参数）
        self.register_buffer('weight_x', sobel_x)
        self.register_buffer('weight_y', sobel_y)

    def forward(self, x):
        # x shape: [batch, channels, height, width]
        batch_size, channels, height, width = x.shape
        
        # 对每个通道分别应用Sobel
        edge_x_list = []
        edge_y_list = []
        
        for c in range(channels):
            # 提取单个通道 [batch, 1, height, width]
            channel_input = x[:, c:c+1, :, :]
            
            # 应用Sobel
            edge_x_c = F.conv2d(channel_input, self.weight_x, padding=1)
            edge_y_c = F.conv2d(channel_input, self.weight_y, padding=1)
            
            edge_x_list.append(edge_x_c)
            edge_y_list.append(edge_y_c)
        
        # 拼接所有通道
        edge_x = torch.cat(edge_x_list, dim=1)
        edge_y = torch.cat(edge_y_list, dim=1)
        
        # 计算梯度幅值
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        return edge

import torch
import torch.nn as nn
import torch.nn.functional as F

# ✅ 将 LargeSobel 移到模块顶层，使其可被pickle序列化
class LargeSobel(nn.Module):
    """大尺寸Sobel边缘检测模块（可序列化版本）"""
    
    def __init__(self, weight_x, weight_y, padding):
        super().__init__()
        self.register_buffer('weight_x', weight_x)
        self.register_buffer('weight_y', weight_y)
        self.padding = padding
    
    def forward(self, x):
        batch_size, channels, height, width = x.shape
        edge_x_list = []
        edge_y_list = []
        
        for c in range(channels):
            channel_input = x[:, c:c+1, :, :]
            edge_x_c = F.conv2d(channel_input, self.weight_x, padding=self.padding)
            edge_y_c = F.conv2d(channel_input, self.weight_y, padding=self.padding)
            edge_x_list.append(edge_x_c)
            edge_y_list.append(edge_y_c)
        
        edge_x = torch.cat(edge_x_list, dim=1)
        edge_y = torch.cat(edge_y_list, dim=1)
        return torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)



class MultiScaleSobelEdgeExtractor(nn.Module):
    """多尺度Sobel边缘提取器（修复版）"""
    
    def __init__(self, channels):
        super().__init__()
        self.sobel_small = SobelEdgeExtractor()
        self.sobel_medium = self._create_large_sobel(5)
        self.sobel_large = self._create_large_sobel(7)
        
        # 融合不同尺度的边缘特征
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
    
    def _create_large_sobel(self, kernel_size):
        """创建更大尺寸的近似Sobel算子"""
        center = kernel_size // 2
        sigma = kernel_size / 4
        
        # 创建坐标网格
        coords = torch.arange(kernel_size, dtype=torch.float32) - center
        x_coords, y_coords = torch.meshgrid(coords, coords, indexing='ij')
        
        # 计算高斯权重
        gaussian = torch.exp(-(x_coords ** 2 + y_coords ** 2) / (2 * sigma ** 2))
        
        # x方向梯度
        sobel_x = x_coords * gaussian
        # y方向梯度
        sobel_y = y_coords * gaussian
        
        # 归一化
        sobel_x = sobel_x / (sobel_x.abs().sum() + 1e-6)
        sobel_y = sobel_y / (sobel_y.abs().sum() + 1e-6)
        
        # 转换为卷积权重（添加维度）
        sobel_x = sobel_x.view(1, 1, kernel_size, kernel_size)
        sobel_y = sobel_y.view(1, 1, kernel_size, kernel_size)
        
        padding = kernel_size // 2
        
        # ✅ 直接引用顶层类，不再是嵌套类
        return LargeSobel(sobel_x, sobel_y, padding)
    
    def forward(self, x):
        edge_s = self.sobel_small(x)
        edge_m = self.sobel_medium(x)
        edge_l = self.sobel_large(x)
        # 拼接不同尺度的边缘特征
        concat = torch.cat([edge_s, edge_m, edge_l], dim=1)
        return self.fusion(concat)


class DirectionEncoder(nn.Module):
    """编码水平和垂直方向的特征"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv_h = nn.Conv2d(
            channels, channels,
            kernel_size=(1, 7),
            padding=(0, 3)
        )
        self.conv_v = nn.Conv2d(
            channels, channels,
            kernel_size=(7, 1),
            padding=(3, 0)
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()

    def forward(self, x):
        h_feat = self.conv_h(x)
        v_feat = self.conv_v(x)
        feat = h_feat + v_feat
        feat = self.bn(feat)
        feat = self.act(feat)
        return feat


class AdvancedGeometryAttention(nn.Module):
    """
    高级几何注意力模块
    结合多尺度边缘特征、方向特征和双重注意力机制
    """
    
    def __init__(self, channels, use_multi_scale=True, use_channel_attn=True):
        super().__init__()
        
        # 1. 多尺度边缘提取
        if use_multi_scale:
            self.edge_extractor = MultiScaleSobelEdgeExtractor(channels)
        else:
            self.edge_extractor = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        
        # 2. 方向编码
        self.direction_encoder = DirectionEncoder(channels)
        
        # 3. 门控融合
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 4. 通道注意力
        if use_channel_attn:
            self.channel_attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, max(channels // 16, 1), kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(channels // 16, 1), channels, kernel_size=1),
                nn.Sigmoid()
            )
        else:
            self.channel_attn = nn.Identity()
        
        # 5. 空间注意力
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 6. 输出变换
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
        
        # 保存配置
        self.use_multi_scale = use_multi_scale
        self.use_channel_attn = use_channel_attn

    def forward(self, x):
        # 提取边缘和方向特征
        edge_feat = self.edge_extractor(x)
        dir_feat = self.direction_encoder(x)
        
        # 门控融合
        gate = self.gate(torch.cat([edge_feat, dir_feat], dim=1))
        geometry_feat = edge_feat * gate + dir_feat * (1 - gate)
        
        # 双重注意力
        channel_w = self.channel_attn(geometry_feat)
        spatial_w = self.spatial_attn(geometry_feat)
        attention = channel_w * spatial_w
        
        # 应用注意力 + 残差连接
        out = x * attention
        out = self.out_conv(out)
        
        # 残差连接
        return out + x


# ==================== 更高效的实现（使用分组卷积） ====================

class EfficientSobelEdgeExtractor(nn.Module):
    """高效的Sobel边缘提取器 - 使用分组卷积"""
    
    def __init__(self, in_channels):
        super().__init__()
        # 创建Sobel核并扩展到所有通道
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        # 扩展到所有输入通道 [out_channels, in_channels, kernel, kernel]
        # 使用分组卷积，每组处理一个通道
        self.register_buffer('weight_x', sobel_x.repeat(in_channels, 1, 1, 1))
        self.register_buffer('weight_y', sobel_y.repeat(in_channels, 1, 1, 1))
        
        self.in_channels = in_channels

    def forward(self, x):
        # 使用分组卷积，groups=in_channels
        edge_x = F.conv2d(x, self.weight_x, padding=1, groups=self.in_channels)
        edge_y = F.conv2d(x, self.weight_y, padding=1, groups=self.in_channels)
        edge = torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        return edge


class EfficientMultiScaleSobelEdgeExtractor(nn.Module):
    """高效的多尺度Sobel边缘提取器"""
    
    def __init__(self, channels):
        super().__init__()
        self.sobel_small = EfficientSobelEdgeExtractor(channels)
        self.sobel_medium = self._create_large_sobel(channels, 5)
        self.sobel_large = self._create_large_sobel(channels, 7)
        
        # 融合不同尺度的边缘特征
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.SiLU()
        )
    
    def _create_large_sobel(self, channels, kernel_size):
        """创建更大尺寸的近似Sobel算子"""
        center = kernel_size // 2
        sigma = kernel_size / 4
        
        # 创建坐标网格
        coords = torch.arange(kernel_size, dtype=torch.float32) - center
        x_coords, y_coords = torch.meshgrid(coords, coords, indexing='ij')
        
        # 计算高斯权重
        gaussian = torch.exp(-(x_coords ** 2 + y_coords ** 2) / (2 * sigma ** 2))
        
        # x方向梯度
        sobel_x = x_coords * gaussian
        # y方向梯度
        sobel_y = y_coords * gaussian
        
        # 归一化
        sobel_x = sobel_x / (sobel_x.abs().sum() + 1e-6)
        sobel_y = sobel_y / (sobel_y.abs().sum() + 1e-6)
        
        # 转换为卷积权重并扩展到所有通道
        sobel_x = sobel_x.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
        sobel_y = sobel_y.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
        
        class LargeSobel(nn.Module):
            def __init__(self, weight_x, weight_y, padding, groups):
                super().__init__()
                self.register_buffer('weight_x', weight_x)
                self.register_buffer('weight_y', weight_y)
                self.padding = padding
                self.groups = groups
            
            def forward(self, x):
                edge_x = F.conv2d(x, self.weight_x, padding=self.padding, groups=self.groups)
                edge_y = F.conv2d(x, self.weight_y, padding=self.padding, groups=self.groups)
                return torch.sqrt(edge_x ** 2 + edge_y ** 2 + 1e-6)
        
        padding = kernel_size // 2
        return LargeSobel(sobel_x, sobel_y, padding, channels)
    
    def forward(self, x):
        edge_s = self.sobel_small(x)
        edge_m = self.sobel_medium(x)
        edge_l = self.sobel_large(x)
        concat = torch.cat([edge_s, edge_m, edge_l], dim=1)
        return self.fusion(concat)


# ==================== 测试代码 ====================

def test_advanced_attention():
    """测试高级几何注意力模块"""
    
    print("=" * 50)
    print("测试 AdvancedGeometryAttention")
    print("=" * 50)
    
    # 测试不同配置
    configs = [
        {"use_multi_scale": True, "use_channel_attn": True},
        {"use_multi_scale": True, "use_channel_attn": False},
        {"use_multi_scale": False, "use_channel_attn": True},
        {"use_multi_scale": False, "use_channel_attn": False},
    ]
    
    for i, config in enumerate(configs):
        print(f"\n配置 {i+1}: {config}")
        
        # 创建模型 - 使用高效的版本
        model = AdvancedGeometryAttention(
            channels=64,
            **config
        )
        # 替换为高效版本
        if config["use_multi_scale"]:
            model.edge_extractor = EfficientMultiScaleSobelEdgeExtractor(64)
        
        # 创建输入
        batch_size = 2
        height, width = 32, 32
        x = torch.randn(batch_size, 64, height, width)
        
        # 前向传播
        with torch.no_grad():
            output = model(x)
        
        print(f"输入形状: {x.shape}")
        print(f"输出形状: {output.shape}")
        print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")
        
        # 检查梯度
        x.requires_grad = True
        output = model(x)
        loss = output.mean()
        loss.backward()
        print(f"梯度正常: {x.grad is not None}")


if __name__ == "__main__":
    # 运行测试
    test_advanced_attention()
        
    print("\n" + "=" * 50)
    print("使用说明")
    print("=" * 50)
    print("""
    # 推荐使用高效版本:
    model = AdvancedGeometryAttention(channels=64, use_multi_scale=True, use_channel_attn=True)
    # 注意: 需要替换 edge_extractor 为高效版本
    model.edge_extractor = EfficientMultiScaleSobelEdgeExtractor(64)
    
    # 或者直接使用修改后的代码（上面的实现已经修复）
    """)