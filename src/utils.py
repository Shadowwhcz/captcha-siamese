"""
工具函数
"""

import torch
from PIL import Image
import numpy as np
import cv2


def preprocess_image(image_path: str, target_size: tuple = (64, 64)) -> torch.Tensor:
    """
    预处理图片
    
    Args:
        image_path: 图片路径
        target_size: 目标尺寸 (H, W)
    
    Returns:
        预处理后的张量 (1, 1, H, W)
    """
    # 读取图片
    img = Image.open(image_path).convert('L')  # 转灰度
    
    # 调整大小
    img = img.resize(target_size, Image.Resampling.BILINEAR)
    
    # 转换为张量
    img_array = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    
    return tensor


def binarize_image(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """二值化图片"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY_INV)
    return binary


def find_character_regions(image: np.ndarray, min_area: int = 50) -> list:
    """
    查找图片中的字符区域
    
    Args:
        image: 二值化图片
        min_area: 最小区域面积
    
    Returns:
        字符区域列表 [(x, y, w, h), ...]
    """
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_area:
            regions.append((x, y, w, h))
    
    # 按 x 坐标排序
    regions.sort(key=lambda r: r[0])
    
    return regions


def split_captcha(image_path: str, output_dir: str) -> list:
    """
    分割验证码图片中的字符
    
    Args:
        image_path: 验证码图片路径
        output_dir: 输出目录
    
    Returns:
        分割后的字符图片路径列表
    """
    import os
    
    # 读取并预处理
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = binarize_image(gray)
    
    # 查找字符区域
    regions = find_character_regions(binary)
    
    os.makedirs(output_dir, exist_ok=True)
    char_paths = []
    
    for i, (x, y, w, h) in enumerate(regions):
        char_img = img[y:y+h, x:x+w]
        char_path = os.path.join(output_dir, f'char_{i}.png')
        cv2.imwrite(char_path, char_img)
        char_paths.append(char_path)
    
    return char_paths


def augment_image(image: np.ndarray) -> list:
    """
    图片增强，生成多个变体
    
    Args:
        image: 输入图片
    
    Returns:
        增强后的图片列表
    """
    augmented = [image]
    
    # 旋转
    rows, cols = image.shape[:2]
    for angle in [-10, -5, 5, 10]:
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        rotated = cv2.warpAffine(image, M, (cols, rows))
        augmented.append(rotated)
    
    # 亮度调整
    for alpha in [0.8, 1.2]:
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=0)
        augmented.append(adjusted)
    
    return augmented