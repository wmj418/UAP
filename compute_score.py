import cv2
import numpy as np
import matplotlib.pyplot as plt

def compute_frequency_score(img, high_freq_ratio=0.2):
    """
    计算图像的频域规律性得分（越高越有方向性/重复性）
    high_freq_ratio：用于屏蔽中心低频区域的比例
    """
    img = img.astype(np.float32) - np.mean(img)  # 零均值化
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift)

    # 构造低频区域 mask（圆形）
    h, w = img.shape
    cy, cx = h // 2, w // 2
    radius = int(min(h, w) * high_freq_ratio)
    y, x = np.ogrid[:h, :w]
    mask = ((y - cy)**2 + (x - cx)**2) <= radius**2

    # 得分 = 高频能量 / 总能量
    total_energy = np.sum(magnitude_spectrum)
    low_freq_energy = np.sum(magnitude_spectrum[mask])
    high_freq_energy = total_energy - low_freq_energy
    score = high_freq_energy / total_energy
    return score, magnitude_spectrum

# ====== 加载图像路径 ======
# img_path1 = r"D:\Tool\JetBrains\PycharmProjects\advProject\PSP_UAP\images\uap\alexnetuap.png"
# img_path2 = r"D:\Tool\JetBrains\PycharmProjects\advProject\PSP_UAP\images\uap\alexnetuap_hybrid.png"
img_path1 = r"D:\Tool\JetBrains\PycharmProjects\advProject\PSP_UAP\images\uap\vgg16uap.png"
img_path2 = r"D:\Tool\JetBrains\PycharmProjects\advProject\PSP_UAP\images\uap\vgg16uap_hybrid.png"
# ====== 加载图像并计算频域规律性得分 ======
img1 = cv2.imread(img_path1, cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(img_path2, cv2.IMREAD_GRAYSCALE)

score1, spectrum1 = compute_frequency_score(img1)
score2, spectrum2 = compute_frequency_score(img2)

print(f"[频域] googlenetuap 规律性得分: {score1:.4f}")
print(f"[频域] googlenetuap_hybrid 规律性得分: {score2:.4f}")

# ====== 可视化频谱图 ======
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(np.log1p(spectrum1), cmap='gray')
plt.title(f"FFT Spectrum\ngooglenetuap\nScore={score1:.4f}")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.log1p(spectrum2), cmap='gray')
plt.title(f"FFT Spectrum\ngooglenetuap_hybrid\nScore={score2:.4f}")
plt.axis('off')

plt.tight_layout()
plt.show()
