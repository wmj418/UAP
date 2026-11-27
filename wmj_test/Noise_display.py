import numpy as np
import noise
from noise import snoise2
import matplotlib.pyplot as plt
from matplotlib.image import imsave
import os

# ------------------- 工具函数 ------------------- #
def normalize_to_uint8(arr):
    arr = (arr - arr.min()) / (arr.max() - arr.min())
    return (arr * 255).astype(np.uint8)

def to_rgb(img):
    """若为单通道图像，转换为 3 通道 RGB"""
    if img.ndim == 2:
        return np.stack([img] * 3, axis=-1)
    return img

def save_and_show(img, filename, title=None):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    imsave(filename, img)
    plt.imshow(img)
    if title: plt.title(title)
    plt.axis('off')
    plt.show()

# ------------------- Perlin 噪声 ------------------- #
def make_perlin_noise(height, width, scale=50, octaves=6, persistence=0.5, lacunarity=2.0):
    noise_img = np.zeros((height, width), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            noise_val = noise.pnoise2(i / scale, j / scale,
                                      octaves=octaves,
                                      persistence=persistence,
                                      lacunarity=lacunarity,
                                      repeatx=width,
                                      repeaty=height,
                                      base=0)
            noise_img[i][j] = noise_val
    return to_rgb(normalize_to_uint8(noise_img))

# ------------------- gauss 噪声 ------------------- #


# ------------------- 1/f（粉红）噪声 ------------------- #
def generate_1_over_f_noise(height, width, beta=1.0):
    fx = np.fft.fftfreq(width).reshape(1, -1)
    fy = np.fft.fftfreq(height).reshape(-1, 1)
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1e-6  # 避免除零
    amplitude = 1 / (f ** beta)
    phase = np.exp(1j * 2 * np.pi * np.random.rand(height, width))
    spectrum = amplitude * phase
    noise = np.fft.ifft2(spectrum).real
    return to_rgb(normalize_to_uint8(noise))

# ------------------- 瑞利噪声 ------------------- #
def generate_rayleigh_noise(height, width, sigma=0.3):
    noise = np.random.rayleigh(scale=sigma, size=(height, width))
    return to_rgb(normalize_to_uint8(noise))

# ------------------- 主函数 ------------------- #
if __name__ == "__main__":
    height, width = 512, 512

    perlin_img = make_perlin_noise(height, width)
    save_and_show(perlin_img, "images/noise/perlin_noise.png", title="Perlin Noise")


    pink_img = generate_1_over_f_noise(height, width, beta=1.0)
    save_and_show(pink_img, "images/noise/pink_noise.png", title="1/f Noise (Pink)")

    rayleigh_img = generate_rayleigh_noise(height, width, sigma=0.3)
    save_and_show(rayleigh_img, "images/noise/rayleigh_noise.png", title="Rayleigh Noise")
