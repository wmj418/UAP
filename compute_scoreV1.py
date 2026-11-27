import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import greycomatrix, greycoprops


# 频域规律性得分计算
def compute_frequency_score(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift)
    log_magnitude_spectrum = np.log(magnitude_spectrum + 1)
    total_energy = np.sum(magnitude_spectrum)
    high_frequency_energy = np.sum(magnitude_spectrum[magnitude_spectrum > np.percentile(magnitude_spectrum, 80)])
    low_frequency_energy = total_energy - high_frequency_energy
    return high_frequency_energy / low_frequency_energy, log_magnitude_spectrum


# 局部自相似度计算
def compute_local_similarity(image):
    block_size = 16
    height, width = image.shape
    blocks = [image[i:i + block_size, j:j + block_size] for i in range(0, height, block_size) for j in
              range(0, width, block_size)]
    similarities = []
    for i, block1 in enumerate(blocks):
        for j, block2 in enumerate(blocks):
            if i != j:
                similarity = np.corrcoef(block1.flatten(), block2.flatten())[0, 1]
                similarities.append(similarity)
    return np.mean(similarities)


# GLCM计算
def compute_glcm(image):
    glcm = greycomatrix(image, [1], [0], symmetric=True, normed=True)
    return glcm


# GLCM特征计算：对比度、同质性、熵
def compute_glcm_features(glcm):
    contrast = greycoprops(glcm, 'contrast')[0, 0]
    homogeneity = greycoprops(glcm, 'homogeneity')[0, 0]
    entropy = -np.sum(glcm * np.log2(glcm + 1e-6))
    return contrast, homogeneity, entropy


# Gabor滤波器特征计算
def gabor_filter(image):
    gabor_kernel = cv2.getGaborKernel((5, 5), 1.0, np.pi / 4, 10, 0.5, 0, ktype=cv2.CV_32F)
    filtered_image = cv2.filter2D(image, cv2.CV_8UC3, gabor_kernel)
    return filtered_image


# 计算综合得分
def calculate_total_score(image):
    # 获取每种方法的得分
    freq_score, _ = compute_frequency_score(image)
    local_score = compute_local_similarity(image)

    glcm = compute_glcm(image)
    contrast, homogeneity, entropy = compute_glcm_features(glcm)

    gabor_score = np.mean(gabor_filter(image))  # Gabor滤波响应的均值

    # 归一化每个得分（假设最大得分为1，最小得分为0）
    freq_score = np.clip(freq_score, 0, 1)
    local_score = np.clip(local_score, 0, 1)
    contrast = np.clip(contrast, 0, 1)
    homogeneity = np.clip(homogeneity, 0, 1)
    entropy = np.clip(entropy, 0, 1)
    gabor_score = np.clip(gabor_score, 0, 1)

    # 加权平均得分（可以根据需要调整权重）
    total_score = 0.25 * (freq_score + local_score + contrast + homogeneity + entropy) + 0.25 * gabor_score

    return total_score


# 加载图像路径
img_path1 = r"/home/ubuntu/tanzhi/PSP_UAP/images/uap/vgg16uap.png"
img_path2 = r"/home/ubuntu/tanzhi/PSP_UAP/images/uapuap/vgg16uap_hybrid.png"

# 加载图像并计算得分
img1 = cv2.imread(img_path1, cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(img_path2, cv2.IMREAD_GRAYSCALE)

score1 = calculate_total_score(img1)
score2 = calculate_total_score(img2)

# 输出结果
print(f"Image 1 Total Regularity Score: {score1:.4f}")
print(f"Image 2 Total Regularity Score: {score2:.4f}")

# 计算频谱
_, spectrum1 = compute_frequency_score(img1)
_, spectrum2 = compute_frequency_score(img2)

# 可视化频谱图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(np.log1p(spectrum1), cmap='gray')
plt.title(f"FFT Spectrum\nvgg16uap\nScore={score1:.4f}")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.log1p(spectrum2), cmap='gray')
plt.title(f"FFT Spectrum\nvgg16uap_hybrid\nScore={score2:.4f}")
plt.axis('off')

plt.tight_layout()
plt.show()
