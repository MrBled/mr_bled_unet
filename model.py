import torch
from torch import nn
from torchvision.utils import save_image
import torch.nn.functional as F
import numpy as np
import math


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
        )

    def forward(self, x):
        return x + self.res(x)


class UpsampleBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ps = nn.PixelShuffle(2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.ps(x))


class PriorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.m_head = nn.Conv2d(3, 32, 3, 1, 1, bias=False)

        self.m_down1 = nn.Sequential(
            ResBlock(32),
            ResBlock(32),
            nn.Conv2d(32, 64, 2, 2, bias=False),
        )
        self.m_down2 = nn.Sequential(
            ResBlock(64),
            ResBlock(64),
            nn.Conv2d(64, 128, 2, 2, bias=False),
        )
        self.m_down3 = nn.Sequential(
            ResBlock(128),
            ResBlock(128),
            nn.Conv2d(128, 256, 2, 2, bias=False),
        )

        self.m_body = nn.Sequential(
            ResBlock(256),
            ResBlock(256),
        )

        self.m_up1 = nn.Sequential(
            nn.Conv2d(256, 512, 3, 1, 1, bias=False),
            UpsampleBlock(),
            ResBlock(128),
            ResBlock(128),
        )
        self.m_up2 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1, bias=False),
            UpsampleBlock(),
            ResBlock(64),
            ResBlock(64),
        )
        self.m_up3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1, bias=False),
            UpsampleBlock(),
            ResBlock(32),
            ResBlock(32),
        )

        self.m_tail = nn.Conv2d(32, 3, 3, 1, 1, bias=False)

    def forward(self, x):
        head = self.m_head(x) # [1,3,512,512] -> [1,32,512,512] ]

        d1 = self.m_down1(head) # [1,32,512,512] -> [1,64,256,256]
        d2 = self.m_down2(d1) # [1,64,256,256] -> [1,128,128,128]
        d3 = self.m_down3(d2) # [1,128,128,128] -> [1,256,64,64]

        body = self.m_body(d3) # [1,256,64,64] -> [1,256,64,64]

        u1 = self.m_up1(body) + d2 # [1,256,64,64] -> [1,128,128,128]
        u2 = self.m_up2(u1) + d1 #[1,128,128,128] -> [1,64,256,256] 
        u3 = self.m_up3(u2) + head # [1,64,256,256] -> [1,32,512,512]

        return self.m_tail(u3) + x # [1,32,512,512] -> [1,3,512,512]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior_net = PriorNet()

    def forward(self, x):
        return self.prior_net(x)
