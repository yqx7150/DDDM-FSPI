import torch
import torch.fft
import numpy as np
from PIL import Image
import os

def process_97x129_img_to_square(img_abs_path):
    # 解析图像所在文件夹和文件名
    img_dir = os.path.dirname(img_abs_path)
    img_name = os.path.basename(img_abs_path)
    img_name_no_ext = os.path.splitext(img_name)[0]
    
    # 读取并标准化图像为97×129灰度图
    img = Image.open(img_abs_path).convert('L')
    img = img.resize((129, 97), Image.Resampling.LANCZOS)
    
    # 转为tensor并进行傅里叶变换
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np)
    fft_result = torch.fft.fft2(img_tensor)
    fft_shift = torch.fft.fftshift(fft_result)
    
    # 裁剪中间97×97正方形频谱
    start_w = (129 - 97) // 2
    fft_square = fft_shift[:, start_w:start_w+97]
    
    # 逆傅里叶变换并归一化
    ifft_shift = torch.fft.ifftshift(fft_square)
    ifft_result = torch.fft.ifft2(ifft_shift)
    img_square = torch.abs(ifft_result)
    img_square = (img_square - img_square.min()) / (img_square.max() - img_square.min()) * 255.0
    img_square = img_square.numpy().astype(np.uint8)
    
    # 保存正方形图像到同一文件夹
    square_img_path = os.path.join(img_dir, img_name_no_ext + "_square.png")
    Image.fromarray(img_square).save(square_img_path)
    print("正方形图像已保存到：" + square_img_path)
    return square_img_path

if __name__ == "__main__":
    # 原始图像绝对路径
    raw_img_path = "/home/a604/code/xzz/data/badge/freq/3.18(44).jpg"
    # 执行处理并保存新图像
    process_97x129_img_to_square(raw_img_path)
