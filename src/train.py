"""
训练脚本
"""

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import SiameseNetwork, ContrastiveLoss


def parse_args():
    parser = argparse.ArgumentParser(description='训练孪生网络验证码识别模型')
    parser.add_argument('--data_dir', type=str, default='data/', help='数据目录')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--save_dir', type=str, default='checkpoints/', help='模型保存目录')
    return parser.parse_args()


def train(args):
    """训练主函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 初始化模型
    model = SiameseNetwork().to(device)
    criterion = ContrastiveLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # TODO: 加载数据集
    # train_loader = DataLoader(...)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    print('开始训练...')
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        
        # TODO: 训练循环
        # for batch_idx, (img1, img2, label) in enumerate(train_loader):
        #     ...
        
        avg_loss = total_loss  # placeholder
        print(f'Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.4f}')
        
        # 保存检查点
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(args.save_dir, f'model_epoch_{epoch+1}.pt')
            torch.save(model.state_dict(), save_path)
            print(f'模型已保存: {save_path}')
    
    # 保存最终模型
    final_path = os.path.join(args.save_dir, 'model_final.pt')
    torch.save(model.state_dict(), final_path)
    print(f'最终模型已保存: {final_path}')


if __name__ == '__main__':
    args = parse_args()
    train(args)