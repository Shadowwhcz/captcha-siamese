"""
孪生神经网络模型定义
"""

import torch
import torch.nn as nn


class SiameseNetwork(nn.Module):
    """孪生神经网络，用于字符相似度匹配"""
    
    def __init__(self, input_channels: int = 1, feature_dim: int = 128):
        super().__init__()
        
        # 共享的特征提取网络
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, feature_dim),
        )
    
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        """单分支前向传播"""
        return self.feature_extractor(x)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple:
        """
        双分支前向传播
        返回: (feature1, feature2)
        """
        output1 = self.forward_once(x1)
        output2 = self.forward_once(x2)
        return output1, output2


class ContrastiveLoss(nn.Module):
    """对比损失函数"""
    
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, output1: torch.Tensor, output2: torch.Tensor, 
                label: torch.Tensor) -> torch.Tensor:
        """
        Args:
            output1: 第一分支输出
            output2: 第二分支输出
            label: 相似标签 (1=相似, 0=不相似)
        
        Returns:
            loss: 对比损失
        """
        distance = nn.functional.pairwise_distance(output1, output2)
        loss = torch.mean(
            label * torch.pow(distance, 2) +
            (1 - label) * torch.pow(torch.clamp(self.margin - distance, min=0), 2)
        )
        return loss


def load_model(path: str, device: str = 'cpu') -> SiameseNetwork:
    """加载训练好的模型"""
    model = SiameseNetwork()
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model