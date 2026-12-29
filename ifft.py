import torch
import torchvision.io as io
import torchvision.utils as vutils
import matplotlib.pyplot as plt

# ======================
# 核心逆傅里叶重建函数
# ======================
def reconstruct_from_spectrum(img_path):
    # 1. 读取频谱图（幅度谱）并预处理
    # 以灰度模式读取，转换为float并归一化到0-1
    img = io.read_image(img_path, mode=io.ImageReadMode.GRAY).float() / 255.0
    img = img.squeeze(0)  # 去除通道维度，得到 [H, W]
    
    # 2. 从幅度谱构建复数频谱（相位默认设为0，若有真实相位可替换）
    mag = img  # 幅度谱
    phase = torch.zeros_like(mag)  # 相位谱（无相位时设为0）
    real = mag * torch.cos(phase)  # 计算实部
    imag = mag * torch.sin(phase)  # 计算虚部
    freq = torch.complex(real, imag)  # 组合成复数频谱
    
    # 3. 逆傅里叶变换 + 归一化
    img_complex = torch.fft.ifft2(freq)  # 2D逆傅里叶变换
    img_recon = torch.abs(img_complex)   # 取模得到重建图像
    # 归一化到0-1区间（保证图像显示正常）
    img_recon = (img_recon - img_recon.min()) / (img_recon.max() - img_recon.min())
    
    return img_recon

spectrum_path = '/home/a604/code/xzz/data/badge/freq/3.18(44).jpg'
# 执行重建
reconstructed_img = reconstruct_from_spectrum(spectrum_path)

# ======================
# 保存 + 显示结果
# ======================
# 保存重建后的图片（路径和原文件同目录，后缀加_recon）
save_path = spectrum_path.replace('.jpg', '_recon.jpg')

# 显示重建结果（可选）
plt.imshow(reconstructed_img.numpy(), cmap='gray')
plt.axis('off')
plt.title('Reconstructed Image from Spectrum')
plt.show()
