import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from torch.nn import functional as F
from typing import Any, cast, Dict, List, Optional, Union
import numpy as np
from torch.nn import Parameter
import torch

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152']


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class INPO(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(INPO, self).__init__()
        self.post_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _preprocess_fft(self, x, scale=8):
        """
        :param x: 输入图像张量，形状为 (B, C, H, W)
        """
        import torch
        from torch.nn import functional as F

        x_fft = torch.fft.fft2(x, norm="ortho")
        x_fft = torch.fft.fftshift(x_fft, dim=[-2, -1]) 
        b, c, h, w = x_fft.shape
        mask = torch.ones_like(x_fft, dtype=torch.bool) 
        mask[:, :, h // 2 - h // scale:h // 2 + h // scale, w // 2 - w // scale:w // 2 + w // scale] = 0  # 中心低频区域置零
        x_fft = x_fft * mask 

        magnitude = torch.abs(x_fft)
        mean_val = torch.mean(magnitude, dim=(-2, -1), keepdim=True)  
        std_val = torch.std(magnitude, dim=(-2, -1), keepdim=True)  
        adaptive_threshold = mean_val + 0.65 * std_val  

        
        x_fft = torch.where(magnitude > adaptive_threshold, x_fft, torch.tensor(0.0, device=x.device))
        x_filtered = torch.fft.ifftshift(x_fft, dim=[-2, -1])
        x_filtered = torch.fft.ifft2(x_filtered, norm="ortho")
        x_filtered = torch.real(x_filtered)  
        x_filtered = F.relu(x_filtered, inplace=True)

        return x_filtered
    
    def forward(self, x):
        fft=self._preprocess_fft(x)
        
        return fft


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=1, zero_init_residual=False):
        super(ResNet, self).__init__()

        self.unfoldSize = 2
        self.unfoldIndex = 0
        assert self.unfoldSize > 1
        assert -1 < self.unfoldIndex and self.unfoldIndex < self.unfoldSize * self.unfoldSize
        self.inplanes = 64
        self.conv1 = nn.Conv2d(6, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512, num_classes)
        self.inp = INPO(3, 3)

        self.gaussian_filter = self.gaussian_kernel(3, 1.0)
        self.gaussian_filter = self.gaussian_filter.unsqueeze(0).unsqueeze(0)
        self.gaussian_filter = self.gaussian_filter.to(torch.float32).to(device)
        self.gaussian_filter = Parameter(self.gaussian_filter, requires_grad=True)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def interpolate(self, img, factor):
        return F.interpolate(F.interpolate(img, scale_factor=factor, mode='nearest', recompute_scale_factor=True), scale_factor=1/factor, mode='nearest', recompute_scale_factor=True)

    def gaussian_blur(self, image, kernel_size=5, sigma=1.0):
        x = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, device=image.device).float()
        gauss = torch.exp(-x ** 2 / (2 * sigma ** 2))
        kernel = torch.outer(gauss, gauss)
        kernel = kernel / kernel.sum()

        kernel = kernel.unsqueeze(0).unsqueeze(0)
        kernel = kernel.expand(image.size(1), 1, kernel_size, kernel_size)

        return F.conv2d(image, kernel, padding=kernel_size // 2, groups=image.size(1))

    def extract_prnu(self, image):
        denoised_image = self.gaussian_blur(image)
        noise_residual = image - denoised_image
        prnu = noise_residual / torch.std(noise_residual, dim=(1, 2, 3), keepdim=True)
        return prnu

    def to_frequency_domain(self, prnu):
        prnu_freq = torch.fft.fft2(prnu, dim=(-2, -1))
        prnu_freq = torch.abs(torch.fft.fftshift(prnu_freq, dim=(-2, -1)))
        return prnu_freq

    def gaussian_kernel(self, kernel_size, sigma):
        x = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
        y = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
        x, y = torch.meshgrid(x, y)
        kernel = torch.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        return kernel

    def local_variation_pattern(self, x):
        b, c, h, w = x.shape

        patches = torch.nn.functional.unfold(
            x,
            kernel_size=3,
            padding=0
        )

        patches = patches.view(
            b,
            c,
            9,
            h-2,
            w-2
        )

        center = patches[:, :, 4:5]

        neighbors = torch.cat(
            [
                patches[:, :, :4],
                patches[:, :, 5:]
            ],
            dim=2
        )

        variation = (neighbors > center).float()

        weights = torch.pow(
            1.25,
            torch.arange(
                8,
                device=x.device,
                dtype=x.dtype
            )
        ).view(1, 1, 8, 1, 1)

        feature = torch.sum(
            variation * weights,
            dim=2
        )

        output = torch.zeros_like(x)
        output[:, :, 1:-1, 1:-1] = feature

        return output

    def forward(self, x):
        inpop = self.inp(x)
        lvp = self.local_variation_pattern(x)

        pl = torch.cat([inpop, lvp], dim=1)
        x = self.conv1(pl * 2.0 / 3.0)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)

        return x


def resnet18(pretrained=False, **kwargs):
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet18']))
    return model


def resnet34(pretrained=False, **kwargs):
    model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet34']))
    return model


def resnet50(pretrained=False, **kwargs):
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
    return model


def resnet101(pretrained=False, **kwargs):
    model = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet101']))
    return model


def resnet152(pretrained=False, **kwargs):
    model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet152']))
    return model
