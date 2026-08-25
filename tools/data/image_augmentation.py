"""Offline augmentation utility for RTMDet-SOSD detector training images."""

import argparse
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageEnhance


def rotate_image(image, angle):
    """随机旋转图片(-15到15度)，保持尺寸不变"""
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return rotated


def color_jitter(image):
    """随机调整图片亮度、对比度和饱和度"""
    # 转换为PIL Image以便使用ImageEnhance
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # 随机调整亮度 (0.8-1.2倍)
    brightness_factor = random.uniform(0.8, 1.2)
    enhancer = ImageEnhance.Brightness(img_pil)
    img_pil = enhancer.enhance(brightness_factor)

    # 随机调整对比度 (0.8-1.2倍)
    contrast_factor = random.uniform(0.8, 1.2)
    enhancer = ImageEnhance.Contrast(img_pil)
    img_pil = enhancer.enhance(contrast_factor)

    # 随机调整饱和度 (0.8-1.2倍)
    saturation_factor = random.uniform(0.8, 1.2)
    enhancer = ImageEnhance.Color(img_pil)
    img_pil = enhancer.enhance(saturation_factor)

    # 转换回OpenCV格式
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def augment_image(image):
    """对图片应用随机增强: 旋转和颜色抖动"""
    # 随机选择是否旋转
    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        image = rotate_image(image, angle)

    # 随机选择是否应用颜色抖动
    if random.random() < 0.5:
        image = color_jitter(image)

    return image


def process_directory(root_dir, min_samples=15):
    """处理目录中的所有类别，确保每个类别至少有min_samples个样本"""
    # 遍历test和train两个主目录
    for main_dir in ["test", "train"]:
        main_dir_path = os.path.join(root_dir, main_dir)
        if not os.path.exists(main_dir_path):
            print(f"警告: 目录 {main_dir_path} 不存在，跳过处理")
            continue

        # 遍历每个类别文件夹
        for class_name in os.listdir(main_dir_path):
            class_dir = os.path.join(main_dir_path, class_name)
            if not os.path.isdir(class_dir):  # 确保是目录
                continue

            # 获取所有图片文件
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]
            image_files = [
                f
                for f in os.listdir(class_dir)
                if any(f.lower().endswith(ext) for ext in image_extensions)
            ]
            num_samples = len(image_files)

            print(f"处理类别: {main_dir}/{class_name}，当前样本数: {num_samples}")

            # 如果样本数不足，进行数据增强
            if num_samples < min_samples:
                needed = min_samples - num_samples
                print(f"  样本不足，需要增强 {needed} 个样本")

                # 生成增强样本
                for i in range(needed):
                    # 随机选择一张原始图片
                    img_path = os.path.join(class_dir, random.choice(image_files))
                    image = cv2.imread(img_path)

                    if image is None:
                        print(f"  警告: 无法读取图片 {img_path}，跳过")
                        continue

                    # 应用增强
                    augmented_image = augment_image(image)

                    # 生成新文件名
                    base_name = os.path.splitext(image_files[0])[0]  # 去掉扩展名
                    ext = os.path.splitext(image_files[0])[1]  # 保留扩展名
                    new_filename = f"{base_name}_aug_{i}{ext}"  # 新文件名
                    new_filepath = os.path.join(class_dir, new_filename)

                    # 保存增强后的图片
                    cv2.imwrite(new_filepath, augmented_image)
                    print(f"  生成增强图片: {new_filename}")

            else:
                print("  样本数充足，无需增强")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="image dataset directory")
    args = parser.parse_args()
    process_directory(args.input)
    print("数据增强完成!")
