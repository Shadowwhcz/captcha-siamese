"""
验证码识别脚本
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
import numpy as np

from model import load_model
from utils import preprocess_image


def parse_args():
    parser = argparse.ArgumentParser(description='识别验证码')
    parser.add_argument('--image', type=str, required=True, help='验证码图片路径')
    parser.add_argument('--templates', type=str, default='templates/', help='字符模板目录')
    parser.add_argument('--model', type=str, default='checkpoints/model_final.pt', help='模型路径')
    parser.add_argument('--threshold', type=float, default=0.5, help='相似度阈值')
    return parser.parse_args()


def load_templates(template_dir: str) -> dict:
    """加载字符模板"""
    templates = {}
    template_path = Path(template_dir)
    
    for char_dir in template_path.iterdir():
        if char_dir.is_dir():
            char = char_dir.name
            templates[char] = []
            for img_path in char_dir.glob('*.png'):
                img = preprocess_image(str(img_path))
                templates[char].append(img)
    
    return templates


def recognize(image_path: str, model, templates: dict, threshold: float = 0.5) -> str:
    """
    识别单个字符
    
    Args:
        image_path: 待识别图片路径
        model: 孪生网络模型
        templates: 字符模板字典
        threshold: 相似度阈值
    
    Returns:
        识别结果字符
    """
    device = next(model.parameters()).device
    input_img = preprocess_image(image_path).unsqueeze(0).to(device)
    
    best_char = None
    best_score = float('inf')
    
    model.eval()
    with torch.no_grad():
        for char, char_templates in templates.items():
            for template in char_templates:
                template_tensor = template.unsqueeze(0).to(device)
                feat1, feat2 = model(input_img, template_tensor)
                distance = torch.nn.functional.pairwise_distance(feat1, feat2).item()
                
                if distance < best_score:
                    best_score = distance
                    best_char = char
    
    # 距离越小越相似，转换为相似度
    similarity = 1 / (1 + best_score)
    
    if similarity >= threshold:
        return best_char, similarity
    else:
        return '?', similarity  # 未识别


if __name__ == '__main__':
    args = parse_args()
    
    # 加载模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(args.model, device)
    
    # 加载模板
    templates = load_templates(args.templates)
    print(f'已加载 {len(templates)} 个字符模板')
    
    # 识别
    result, confidence = recognize(args.image, model, templates, args.threshold)
    print(f'识别结果: {result} (置信度: {confidence:.2%})')