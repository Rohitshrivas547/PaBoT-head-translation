import os
import numpy as np
import torch
import lpips
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from PIL import Image
from torchvision import transforms

fake_dir = './results/head_exp/test_latest/images/fake_B'
real_dir = './results/head_exp/test_latest/images/real_B'

transform = transforms.ToTensor()

lpips_model = lpips.LPIPS(net='alex')

psnr_list = []
ssim_list = []
lpips_list = []

for img_name in os.listdir(fake_dir):
    fake_path = os.path.join(fake_dir, img_name)
    real_path = os.path.join(real_dir, img_name)

    if not os.path.exists(real_path):
        continue

    fake_img = Image.open(fake_path).convert('RGB')
    real_img = Image.open(real_path).convert('RGB')

    fake_np = np.array(fake_img)
    real_np = np.array(real_img)

    # PSNR
    psnr = peak_signal_noise_ratio(real_np, fake_np, data_range=255)
    psnr_list.append(psnr)

    # SSIM
    ssim = structural_similarity(real_np, fake_np, channel_axis=2, data_range=255)
    ssim_list.append(ssim)

    # LPIPS
    fake_tensor = transform(fake_img).unsqueeze(0) * 2 - 1
    real_tensor = transform(real_img).unsqueeze(0) * 2 - 1
    lp = lpips_model(fake_tensor, real_tensor)
    lpips_list.append(lp.item())

print("\n===== RESULTS =====")
print(f"PSNR:  {np.mean(psnr_list):.2f}")
print(f"SSIM:  {np.mean(ssim_list):.4f}")
print(f"LPIPS: {np.mean(lpips_list):.4f}")