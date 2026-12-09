import cv2
import numpy as np
from skimage import util, filters, exposure
import random

def add_ink_bleeding(mask, sigma=1.0):
    """模拟墨水晕染：对印章掩码做高斯模糊 + 非线性扩散"""
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=sigma)
    # 可选：增强边缘扩散
    # blurred = cv2.dilate(blurred, np.ones((2,2)), iterations=1)
    return np.clip(blurred, 0, 1)

def simulate_paper_yellowing(image):
    """模拟纸张泛黄：增加黄色/褐色色调，降低亮度"""
    if image.shape[2] != 3:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # 泛黄系数（随机强度）
    yellow_tint = np.array([10, 20, 40])  # B, G, R 偏移（R>G>B）
    tint = np.random.uniform(0.3, 0.8)
    yellow_shift = yellow_tint * tint
    
    image = image.astype(np.float32)
    image += yellow_shift
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    # 整体轻微变暗
    image = cv2.convertScaleAbs(image, alpha=random.uniform(0.85, 0.95), beta=0)
    return image

def add_random_stains(image, num_stains=3):
    """添加随机污渍（褐色/灰色斑点）"""
    h, w = image.shape[:2]
    stained = image.copy()
    
    for _ in range(num_stains):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        radius = random.randint(5, 25)
        intensity = random.randint(30, 100)  # 污渍深浅
        
        # 创建圆形污渍
        overlay = np.zeros_like(image)
        color = (random.randint(20, 60), random.randint(30, 70), random.randint(60, 100))  # 褐色系
        cv2.circle(overlay, (x, y), radius, color, -1)
        
        # 高斯模糊使边缘柔和
        overlay = cv2.GaussianBlur(overlay, (15, 15), 0)
        
        # 混合到原图
        alpha = random.uniform(0.3, 0.6)
        stained = cv2.addWeighted(stained, 1 - alpha, overlay, alpha, 0)
    
    return stained

def degrade_resolution(image, downscale_factor=0.5):
    """模拟低分辨率扫描：下采样再上采样"""
    h, w = image.shape[:2]
    new_w, new_h = int(w * downscale_factor), int(h * downscale_factor)
    low_res = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    degraded = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC)
    return degraded

def add_scanning_artifacts(image):
    """添加扫描常见伪影：轻微运动模糊 + JPEG 噪声"""
    # 1. 轻微运动模糊（随机方向）
    kernel_size = random.choice([3, 5])
    angle = random.uniform(0, 180)
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    kernel[center, :] = np.linspace(0.1, 1, kernel_size)
    kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((center, center), angle, 1.0), (kernel_size, kernel_size))
    kernel = kernel / kernel.sum()
    blurred = cv2.filter2D(image, -1, kernel)
    
    # 2. JPEG 压缩伪影（通过 imencode 模拟）
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(60, 85)]
    _, encimg = cv2.imencode('.jpg', blurred, encode_param)
    jpeg_artifact = cv2.imdecode(encimg, 1)
    
    return jpeg_artifact


def detect_dominant_color(image, mask):
    """
    根据mask区域检测图像中的主要颜色。
    返回一个代表主要颜色的字符串，如'red', 'blue', 'black'等。
    """
    # 提取掩码区域的像素
    masked_pixels = image[mask > 0]
    
    if len(masked_pixels) == 0:
        return "none"  # 如果没有有效的像素点
    
    # 如果图像是灰度图像，则转换为彩色图像
    if len(masked_pixels.shape) < 2 or masked_pixels.shape[1] < 3:
        print("警告: 输入图像似乎是灰度图像，无法准确判断颜色")
        return "gray"
    
    # 计算每个通道的平均值
    avg_color_per_row = np.average(masked_pixels, axis=0)
    
    # 确保我们得到的是一个包含三个元素的数组
    if avg_color_per_row.size != 3:
        return "none"
    
    avg_color = avg_color_per_row
    
    # 基于某些阈值或规则来决定主要颜色，以下仅为示意
    if avg_color[0] > avg_color[1] and avg_color[0] > avg_color[2]:  # B通道最大
        return "blue"
    elif avg_color[1] > avg_color[0] and avg_color[1] > avg_color[2]:  # G通道最大
        return "other"
    elif avg_color[2] > avg_color[0] and avg_color[2] > avg_color[1]:  # R通道最大
        return "red"
    else:
        return "other"

def apply_random_aging_degradation(image, stamp_mask=None):
    """
    对图像施加随机老化退化。
    如果提供了 stamp_mask（0~1 的 float 掩码），会先对其做晕染再叠加。
    否则直接对整图退化（适用于已合成印章的图像）。
    """
    h, w = image.shape[:2]
    
    # 如果有印章掩码，先处理印章
    if stamp_mask is not None:
        assert stamp_mask.shape[:2] == (h, w), "Mask和图像尺寸不匹配"
        
        # 随机晕染强度
        bleed_sigma = random.uniform(0.8, 2.0)
        stamp_mask = add_ink_bleeding(stamp_mask, sigma=bleed_sigma)
        
        # 检测印章颜色
        stamp_color = detect_dominant_color(image, stamp_mask)
        
        # 根据颜色选择数值
        color_map = {
            'blue': (random.uniform(80, 180), 0, 0),
            'red': (0, 0, random.uniform(40, 70)),
            'other': (random.uniform(80, 180),)*3,
        }
        
        stamp_rgb = np.zeros((h, w, 3), dtype=np.float32)
        for i in range(3):  # 对每个通道赋值
            stamp_rgb[..., i] = stamp_mask * color_map[stamp_color][i]
        stamp_rgb = np.clip(stamp_rgb, 0, 255).astype(np.uint8)
        
        alpha = random.uniform(0.4, 0.75)
        image = cv2.addWeighted(image, 1 - alpha, stamp_rgb, alpha, 0)
    
    # 1. 纸张泛黄
    if random.random() > 0.3:
        image = simulate_paper_yellowing(image)
    
    # 2. 添加污渍
    # if random.random() > 0.5:
    #     num = random.randint(1, 5)
    #     image = add_random_stains(image, num_stains=num)
    
    # 3. 分辨率退化
    if random.random() > 0.4:
        factor = random.uniform(0.6, 0.85)
        image = degrade_resolution(image, downscale_factor=factor)
    
    # 4. 扫描伪影
    if random.random() > 0.3:
        image = add_scanning_artifacts(image)
    
    # 5. 高斯噪声（模拟传感器噪声）
    if random.random() > 0.5:
        image = util.random_noise(image, mode='gaussian', var=random.uniform(0.0005, 0.002))
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    
    # 6. 局部对比度降低（模拟老化褪色）
    if random.random() > 0.4:
        # 使用 rescale_intensity 来代替 adjust_contrast
        p2, p98 = np.percentile(image, (0.5, 99.5))  # 取得图像的0.5%和99.5%百分位数作为新范围
        image = exposure.rescale_intensity(image, in_range=(p2, p98))

    return image

# ======================
# 示例使用
# ======================
if __name__ == "__main__":
    # stamp_mask = cv2.imread('122020_2011_n_42_2(176)_2_0_0_mask.png', cv2.IMREAD_GRAYSCALE)
    # bg = cv2.imread('122020_2011_n_42_2(176)_2_0_0.png')
    
    # # 应用随机老化退化（包含印章合成 + 老化）
    # degraded = apply_random_aging_degradation(bg, stamp_mask=stamp_mask)
    
    # # 保存结果
    # cv2.imwrite("aged_document_with_stamp.jpg", degraded)
    # print("已生成老化文档图像: aged_document_with_stamp.jpg")


    # stamp_mask = cv2.imread('122020_2011_n_42_2(176)_2_0_0_mask.png', cv2.IMREAD_GRAYSCALE)
    bg = cv2.imread('join_bg.jpg')
    
    # 应用随机老化退化（包含印章合成 + 老化）
    degraded = apply_random_aging_degradation(bg)
    
    # 保存结果
    cv2.imwrite("aged_document_with_stamp.jpg", degraded)
    print("已生成老化文档图像: aged_document_with_stamp.jpg")