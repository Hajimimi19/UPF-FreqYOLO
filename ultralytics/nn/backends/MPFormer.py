"""
MultPoolFormer
"""

import torch
import torch.nn as nn

import os
import copy
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from timm.models.layers import DropPath, trunc_normal_, to_2tuple
from timm.models.registry import register_model


def stem(in_chs, out_chs):
    return nn.Sequential(
        nn.Conv2d(in_chs, out_chs // 2, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_chs // 2),
        nn.ReLU(),
        nn.Conv2d(out_chs // 2, out_chs, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(out_chs),
        nn.ReLU(), )

class Embedding(nn.Module):
    """
    Patch Embedding that is implemented by a layer of conv.
    Input: tensor in shape [B, C, H, W]
    Output: tensor in shape [B, C, H/stride, W/stride]
    """

    def __init__(self, patch_size=16, stride=16, padding=0,
                 in_chans=3, embed_dim=768, norm_layer=nn.BatchNorm2d):
        super().__init__()
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size,
                              stride=stride, padding=padding)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class MKLI(nn.Module):
    """
    Multi Kernel Local Integration
    """
    def __init__(self, dim, ratio=1, act_layer=nn.GELU, norm_layer=nn.BatchNorm2d):
        super().__init__()
        mid_dim = round(ratio * dim)
        self.proj1 = nn.Conv2d(dim, mid_dim, 1, 1, 0, bias=False)
        self.norm_layer = norm_layer(mid_dim)
        self.conv3 = nn.Conv2d(mid_dim, mid_dim, 3, 1, 1, groups=mid_dim)
        self.conv5 = nn.Conv2d(mid_dim, mid_dim, 5, 1, 2, groups=mid_dim)
        self.act_layer1 = act_layer()
        self.act_layer2 = act_layer()
        self.proj2 = nn.Conv2d(mid_dim, dim, 1, 1, 0)

    def forward(self, x):
        mid_x = self.norm_layer(self.proj1(x))
        x3 = self.act_layer1(self.conv3(mid_x))
        x5 = self.act_layer2(self.conv5(mid_x))
        agg_x = x3 + x5

        return self.proj2(agg_x)


class MPSA(nn.Module):
    """
    Mult-pool self-attention
    """

    def __init__(self, dim=512, attn_bias=False, proj_bias=False, attn_drop = 0., proj_drop=0., pool_size: int = 1):
        super().__init__()
        self.embed_dim = dim
        self.qkv = nn.Conv2d(dim, 1 + (2 * dim), 1, stride=1, padding=0, bias=attn_bias)

        self.pool_size = pool_size
        self.avg_pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))

        self.proj = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            bias=proj_bias,
            kernel_size=1,
        )
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.act_layer = nn.GELU()

    def forward(self, x):
        q, k, v = self.qkv(x).split([1, self.embed_dim, self.embed_dim], dim=1)

        qk = self.attn_drop(F.sigmoid(q) * k)

        agg = self.avg_pool(qk)

        out = agg * self.act_layer(v)
        
        out = self.proj(out)

        out = self.proj_drop(out)
        return out


class MPFormerBlock(nn.Module):
    """
    MultPoolFormer Block
    """
    def __init__(self, dim, mlp_ratio=4., attn_bias=False, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.BatchNorm2d, use_checkpoint=False):
        super().__init__()
        self.local_integration = MKLI(dim, ratio=1, act_layer=act_layer, norm_layer=norm_layer)
        self.norm1 = norm_layer(dim)
        self.attn = MPSA(dim, attn_bias=attn_bias, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.use_checkpoint = use_checkpoint

    def _forward(self, x):
        x = x + self.local_integration(x)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

    def forward(self, x):
        if self.use_checkpoint and self.training:
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)


def Stage(dim, index, layers, mlp_ratio=4., act_layer=nn.GELU, attn_bias=False, drop=0., drop_path_rate=0., use_checkpoint=False):
    """
    Each Stage contains n MPFormerBlocks
    """
    blocks = []
    for block_idx in range(layers[index]):
        block_dpr = drop_path_rate * (block_idx + sum(layers[:index])) / (sum(layers) - 1)

        blocks.append(
            MPFormerBlock(
                dim, mlp_ratio=mlp_ratio, attn_bias=attn_bias, drop=drop, drop_path=block_dpr,
                act_layer=act_layer, norm_layer=nn.BatchNorm2d, use_checkpoint=use_checkpoint)
        )
    blocks = nn.Sequential(*blocks)
    return blocks

class MultPoolFormer(nn.Module):
    def __init__(self, layers, embed_dims, mlp_ratios=4, downsamples=[True, True, True, True], norm_layer=nn.BatchNorm2d, attn_bias=False,
                 act_layer=nn.GELU, num_classes=1000, drop_rate=0., drop_path_rate=0., fork_feat=True,
                 init_cfg=None, pretrained=None, distillation=True, use_checkpoint=True, **kwargs):
        super().__init__()

        if not fork_feat:
            self.num_classes = num_classes
        self.fork_feat = fork_feat
        self.channel = embed_dims
        self.patch_embed = stem(3, embed_dims[0])

        network = []
        for i in range(len(layers)):
            stage = Stage(embed_dims[i], i, layers, mlp_ratio=mlp_ratios, act_layer=act_layer,
                          attn_bias=attn_bias, drop=drop_rate, drop_path_rate=drop_path_rate, use_checkpoint=use_checkpoint)

            network.append(stage)
            if i >= len(layers) - 1:
                break
            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                # downsampling between two stages
                network.append(
                    Embedding(
                        patch_size=3, stride=2, padding=1, in_chans=embed_dims[i],
                        embed_dim=embed_dims[i+1], norm_layer=nn.BatchNorm2d)
                )

        self.network = nn.ModuleList(network)

        if self.fork_feat:
            # add a norm layer for each output
            self.out_indices = [0, 2, 4, 6]
            for i_emb, i_layer in enumerate(self.out_indices):
                if i_emb == 0 and os.environ.get('FORK_LAST3', None):
                    layer = nn.Identity()
                else:
                    layer = norm_layer(embed_dims[i_emb])
                layer_name = f'norm{i_layer}'
                self.add_module(layer_name, layer)
        else:
            # Classifier head
            self.norm = norm_layer(embed_dims[-1])
            self.head = nn.Linear(
                embed_dims[-1], num_classes) if num_classes > 0 \
                else nn.Identity()
            self.dist = distillation
            if self.dist:
                self.dist_head = nn.Linear(
                    embed_dims[-1], num_classes) if num_classes > 0 \
                    else nn.Identity()

        self.apply(self.cls_init_weights)

        self.init_cfg = copy.deepcopy(init_cfg)
        # load pre-trained model
        if self.fork_feat and (
                self.init_cfg is not None or pretrained is not None):
            self.init_weights()

    # init for classification
    def cls_init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # init for mmdetection or mmsegmentation by loading
    # imagenet pre-trained weights
    def init_weights(self, pretrained=None):
        pass

    def forward_tokens(self, x):
        outs = []
        for idx, block in enumerate(self.network):
            x = block(x)
            if self.fork_feat and idx in self.out_indices:
                norm_layer = getattr(self, f'norm{idx}')
                x_out = norm_layer(x)
                outs.append(x_out)
        if self.fork_feat:
            return outs
        return x

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.forward_tokens(x)
        if self.fork_feat:
            # otuput features of four stages for dense prediction
            return x
        x = self.norm(x)
        if self.dist:
            cls_out = self.head(x.flatten(2).mean(-1)), self.dist_head(x.flatten(2).mean(-1))
            if not self.training:
                cls_out = (cls_out[0] + cls_out[1]) / 2
        else:
            cls_out = self.head(x.flatten(2).mean(-1))
        # for image classification
        return cls_out

def load_pretrained_weights(model, checkpoint_path):
    """
    加载预训练权重（自动处理分类到特征的转换）
    """
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # 提取state_dict
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # 获取模型当前的state_dict
    model_dict = model.state_dict()
    
    # 过滤和转换权重
    pretrained_dict = {}
    for k, v in state_dict.items():
        # 跳过分类头
        if k.startswith('head.') or k.startswith('dist_head.'):
            continue
        
        # 转换norm层键名
        if k.startswith('norm.'):
            new_k = k.replace('norm.', 'norm6.')
            if new_k in model_dict and v.shape == model_dict[new_k].shape:
                pretrained_dict[new_k] = v
                continue
        
        # 检查键是否匹配
        if k in model_dict and v.shape == model_dict[k].shape:
            pretrained_dict[k] = v
    
    # 加载权重
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict, strict=False)
    
    print(f"✓ 成功加载 {len(pretrained_dict)} 个参数")
    print(f"  模型总参数: {len(model_dict)}")
    
    return model
# ======================================================================================================================

@register_model
def MultPoolFormer_XS(**kwargs):
    use_checkpoint = kwargs.pop('use_checkpoint', False)
    model = MultPoolFormer(
        layers=[2, 2, 4, 2], embed_dims=[48, 56, 112, 220], mlp_ratios=4, downsamples=[True, True, True, True],
        norm_layer=nn.BatchNorm2d, attn_bias=False, act_layer=nn.GELU, drop_rate=0.,
        fork_feat=True, init_cfg=None, use_checkpoint=use_checkpoint, **kwargs)
    return model

@register_model
def MultPoolFormer_S(**kwargs):
    use_checkpoint = kwargs.pop('use_checkpoint', False)
    model = MultPoolFormer(
        layers=[3, 3, 6, 3], embed_dims=[48, 64, 128, 256], mlp_ratios=4, downsamples=[True, True, True, True],
        norm_layer=nn.BatchNorm2d, attn_bias=False, act_layer=nn.GELU, drop_rate=0.,
        fork_feat=True, init_cfg=None, use_checkpoint=use_checkpoint, **kwargs)
    checkpoint_path = r'ultralytics-main\ultralytics\nn\backends\checkpoint\MultPoolFormer_S.pth'  
    model=load_pretrained_weights(model, checkpoint_path)
    return model

@register_model
def MultPoolFormer_M(**kwargs):
    use_checkpoint = kwargs.pop('use_checkpoint', False)
    model = MultPoolFormer(
        layers=[3, 3, 6, 3], embed_dims=[64, 96, 192, 384], mlp_ratios=4, downsamples=[True, True, True, True],
        norm_layer=nn.BatchNorm2d, attn_bias=False, act_layer=nn.GELU, drop_rate=0.,
        fork_feat=True, init_cfg=None, use_checkpoint=use_checkpoint, **kwargs)
    # checkpoint_path = r'ultralytics-main\ultralytics\nn\backends\checkpoint\MultPoolFormer_M.pth'  
    # model=load_pretrained_weights(model, checkpoint_path)
    return model

@register_model
def MultPoolFormer_L(**kwargs):
    use_checkpoint = kwargs.pop('use_checkpoint', True)
    model = MultPoolFormer(
        layers=[3, 3, 6, 3], embed_dims=[96, 128, 256, 512], mlp_ratios=4, downsamples=[True, True, True, True],
        norm_layer=nn.BatchNorm2d, attn_bias=False, act_layer=nn.GELU, drop_rate=0.,
        fork_feat=True, init_cfg=None, use_checkpoint=use_checkpoint, **kwargs)
    checkpoint_path = r'ultralytics-main\ultralytics\nn\backends\checkpoint\MultPoolFormer_L.pth'  
    model=load_pretrained_weights(model, checkpoint_path)
    return model


# ======================================================================================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    from thop import profile, clever_format

    # 使用示例
    net = MultPoolFormer_L()
    checkpoint_path = 'MultPoolFormer_L.pth'  # 你的权重路径
    net=load_pretrained_weights(net, checkpoint_path)
    net.eval()
    x = torch.rand((1, 3, 224, 224))
    for i in net(x):
        print(i.size())
    out = net(x)
    print(out[0].shape)
    print('Net Params: {:d}'.format(int(count_parameters(net))))

    flops, params = profile(net, inputs=(x,))
    flops, params = clever_format([flops, params], "%.3f")
    print('Params: ', params, '\tFlops: ', flops)
