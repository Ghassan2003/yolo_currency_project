#!/usr/bin/env python3
"""
تحويلات واقعية محاكاة للكاميرا + تنظيم بيانات YOLO classification
Realistic Camera Augmentation + YOLO Dataset Preparation

هذا السكريبت يحاكي الظروف الحقيقية التي تلتقط بها الكاميرا صور العملات:
- تدوير بزوايا مختلفة
- قلب أفقي وعمودي
- تشويه منظوري (perspective warp)
- تغيير الإضاءة والتباين
- ضبابية حركة (motion blur)
- ضوضاء كاميرا
- تغيير حجم وتقريب
- خلفيات مختلفة
- ظلال وإضاءة غير متساوية
- حواف داكنة (vignette)
"""

import os
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
import random
import logging
import shutil

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw_images"
TRAIN_DIR = BASE_DIR / "data" / "train"
TEST_DIR = BASE_DIR / "data" / "test"

CATEGORIES = [
    "new_25", "new_50", "new_100", "new_200", "new_500", "new_1000",
    "old_50", "old_100", "old_200", "old_500", "old_1000", "old_2000",
    "old_5000", "old_50_2009", "old_100_2009"
]

LABELS_AR = {
    "new_25": "خمسة وعشرون ليرة سورية جديدة",
    "new_50": "خمسون ليرة سورية جديدة",
    "new_100": "مئة ليرة سورية جديدة",
    "new_200": "مئتان ليرة سورية جديدة",
    "new_500": "خمسمئة ليرة سورية جديدة",
    "new_1000": "ألف ليرة سورية جديدة",
    "old_50": "خمسون ليرة سورية قديمة",
    "old_100": "مئة ليرة سورية قديمة",
    "old_200": "مئتان ليرة سورية قديمة",
    "old_500": "خمسمئة ليرة سورية قديمة",
    "old_1000": "ألف ليرة سورية قديمة",
    "old_2000": "ألفا ليرة سورية قديمة",
    "old_5000": "خمسة آلاف ليرة سورية قديمة",
    "old_50_2009": "خمسون ليرة سورية قديمة",
    "old_100_2009": "مئة ليرة سورية قديمة",
}


# ============================================================
# تحويلات واقعية - Realistic Camera Augmentations
# ============================================================

class RealisticAugmentor:
    """مُعزز واقعي يحاكي ظروف التصوير بالكاميرا الحقيقية"""

    def __init__(self, output_size=(224, 224)):
        self.output_size = output_size

    def rotate_random(self, img):
        """تدوير بزاوية عشوائية (محاكاة إمالة اليد)"""
        angle = random.uniform(-30, 30)
        return img.rotate(angle, expand=False, fillcolor=(240, 240, 235),
                         resample=Image.BICUBIC)

    def rotate_90_180_270(self, img):
        """تدوير بزوايا قياسية"""
        angle = random.choice([90, 180, 270])
        return img.rotate(angle, expand=False, resample=Image.BICUBIC)

    def flip_horizontal(self, img):
        """قلب أفقي (الوجه الخلفي للعملة)"""
        return img.transpose(Image.FLIP_LEFT_RIGHT)

    def flip_vertical(self, img):
        """قلب عمودي"""
        return img.transpose(Image.FLIP_TOP_BOTTOM)

    def perspective_warp(self, img):
        """تشويه منظوري (محاكاة زاوية التصوير)"""
        arr = np.array(img)
        h, w = arr.shape[:2]

        # نقاط المصدر والهدف
        max_offset = min(h, w) * 0.15
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([
            [random.randint(0, int(max_offset)), random.randint(0, int(max_offset))],
            [w - random.randint(0, int(max_offset)), random.randint(0, int(max_offset))],
            [w - random.randint(0, int(max_offset)), h - random.randint(0, int(max_offset))],
            [random.randint(0, int(max_offset)), h - random.randint(0, int(max_offset))]
        ])

        matrix = cv2.getPerspectiveTransform(src, dst)
        result = cv2.warpPerspective(arr, matrix, (w, h),
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(240, 240, 235))
        return Image.fromarray(result)

    def perspective_warp_extreme(self, img):
        """تشويه منظوري شديد (زاوية تصوير حادة)"""
        arr = np.array(img)
        h, w = arr.shape[:2]
        max_offset = min(h, w) * 0.25

        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([
            [random.randint(0, int(max_offset)), random.randint(0, int(max_offset))],
            [w - random.randint(0, int(max_offset)), random.randint(0, int(max_offset * 0.5))],
            [w - random.randint(0, int(max_offset * 0.5)), h - random.randint(0, int(max_offset))],
            [random.randint(0, int(max_offset * 0.5)), h - random.randint(0, int(max_offset))]
        ])

        matrix = cv2.getPerspectiveTransform(src, dst)
        result = cv2.warpPerspective(arr, matrix, (w, h),
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=(240, 240, 235))
        return Image.fromarray(result)

    def brightness_change(self, img):
        """تغيير السطوع (محاكاة إضاءة مختلفة)"""
        factor = random.uniform(0.4, 1.8)
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)

    def contrast_change(self, img):
        """تغيير التباين"""
        factor = random.uniform(0.5, 1.8)
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)

    def saturation_change(self, img):
        """تغيير التشبع (محاكاة مصادر إضاءة مختلفة)"""
        factor = random.uniform(0.3, 2.0)
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(factor)

    def sharpness_change(self, img):
        """تغيير الحدة"""
        factor = random.uniform(0.3, 3.0)
        enhancer = ImageEnhance.Sharpness(img)
        return enhancer.enhance(factor)

    def motion_blur(self, img):
        """ضبابية الحركة (محاكاة اهتزاز الكاميرا)"""
        arr = np.array(img)
        ksize = random.choice([3, 5, 7, 9])
        kernel = np.zeros((ksize, ksize))
        if random.random() < 0.5:
            # أفقي
            kernel[ksize // 2, :] = 1.0 / ksize
        else:
            # عمودي
            kernel[:, ksize // 2] = 1.0 / ksize
        result = cv2.filter2D(arr, -1, kernel)
        return Image.fromarray(result)

    def gaussian_blur(self, img):
        """ضبابية غاوسية (صورة خارج التركيز)"""
        radius = random.uniform(0.5, 2.5)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    def camera_noise(self, img):
        """ضوضاء كاميرا (ISO عالي)"""
        arr = np.array(img).astype(np.float32)
        noise_level = random.randint(5, 40)

        # ضوضاء غاوسية
        if random.random() < 0.5:
            noise = np.random.normal(0, noise_level, arr.shape)
        else:
            # ضوضاء ملح وفلفل
            noise = np.zeros_like(arr)
            prob = noise_level / 255.0
            salt = np.random.random(arr.shape[:2]) < prob * 0.5
            pepper = np.random.random(arr.shape[:2]) < prob * 0.5
            noise[salt] = 255
            noise[pepper] = 0

        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def zoom_in(self, img):
        """تقريب (التصوير من مسافة قريبة)"""
        w, h = img.size
        zoom = random.uniform(1.1, 1.5)
        new_w, new_h = int(w * zoom), int(h * zoom)
        zoomed = img.resize((new_w, new_h), Image.LANCZOS)
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        return zoomed.crop((left, top, left + w, top + h))

    def zoom_out(self, img):
        """تبعيد (التصوير من مسافة بعيدة)"""
        w, h = img.size
        zoom = random.uniform(0.6, 0.9)
        new_w, new_h = int(w * zoom), int(h * zoom)
        zoomed = img.resize((new_w, new_h), Image.LANCZOS)
        bg = Image.new('RGB', (w, h), (240, 240, 235))
        bg.paste(zoomed, ((w - new_w) // 2, (h - new_h) // 2))
        return bg

    def crop_random(self, img):
        """قص جزء من الصورة"""
        w, h = img.size
        crop_pct = random.uniform(0.05, 0.2)
        left = random.randint(0, int(w * crop_pct))
        top = random.randint(0, int(h * crop_pct))
        right = w - random.randint(0, int(w * crop_pct))
        bottom = h - random.randint(0, int(h * crop_pct))
        cropped = img.crop((left, top, right, bottom))
        return cropped.resize((w, h), Image.LANCZOS)

    def add_shadow(self, img):
        """إضافة ظل (محاكاة ظل اليد)"""
        arr = np.array(img)
        h, w = arr.shape[:2]

        # Create gradient shadow
        shadow = np.zeros_like(arr, dtype=np.float32)
        direction = random.choice(['top', 'bottom', 'left', 'right', 'corner'])

        if direction == 'top':
            for i in range(h // 3):
                alpha = (1 - i / (h // 3)) * random.uniform(0.2, 0.5)
                shadow[i, :, :] = alpha * 80
        elif direction == 'bottom':
            for i in range(h - h // 3, h):
                alpha = ((i - (h - h // 3)) / (h // 3)) * random.uniform(0.2, 0.5)
                shadow[i, :, :] = alpha * 80
        elif direction == 'left':
            for j in range(w // 3):
                alpha = (1 - j / (w // 3)) * random.uniform(0.2, 0.5)
                shadow[:, j, :] = alpha * 80
        elif direction == 'right':
            for j in range(w - w // 3, w):
                alpha = ((j - (w - w // 3)) / (w // 3)) * random.uniform(0.2, 0.5)
                shadow[:, j, :] = alpha * 80
        else:
            cx, cy = random.randint(0, w), random.randint(0, h)
            max_dist = np.sqrt(w**2 + h**2)
            for i in range(h):
                for j in range(w):
                    dist = np.sqrt((j - cx)**2 + (i - cy)**2) / max_dist
                    alpha = max(0, (1 - dist) * random.uniform(0.1, 0.3))
                    shadow[i, j, :] = alpha * 60

        result = np.clip(arr.astype(np.float32) - shadow, 0, 255).astype(np.uint8)
        return Image.fromarray(result)

    def uneven_lighting(self, img):
        """إضاءة غير متساوية (محاكاة إضاءة سقف/نافذة)"""
        arr = np.array(img).astype(np.float32)
        h, w = arr.shape[:2]

        # Create radial gradient
        cx = random.randint(w // 4, 3 * w // 4)
        cy = random.randint(h // 4, 3 * h // 4)
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        max_dist = np.sqrt(w**2 + h**2)
        gradient = 1.0 - (dist / max_dist) * random.uniform(0.2, 0.5)

        # Apply to each channel
        for c in range(3):
            arr[:, :, c] *= gradient

        result = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(result)

    def vignette(self, img):
        """حواف داكنة (vignette effect - عدسة الكاميرا)"""
        arr = np.array(img).astype(np.float32)
        h, w = arr.shape[:2]

        cx, cy = w / 2, h / 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
        max_dist = np.sqrt(cx**2 + cy**2)

        strength = random.uniform(0.3, 0.7)
        vignette = 1.0 - strength * (dist / max_dist) ** 2

        for c in range(3):
            arr[:, :, c] *= vignette

        result = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(result)

    def add_background(self, img):
        """وضع العملة على خلفية مختلفة"""
        w, h = img.size
        bg_colors = [
            (240, 240, 235),  # أبيض ورقي
            (200, 200, 195),  # رمادي فاتح
            (180, 170, 160),  # بيج
            (160, 160, 155),  # رمادي
            (220, 215, 210),  # كريمي
            (245, 243, 240),  # أبيض دافئ
        ]
        bg_color = random.choice(bg_colors)
        bg = Image.new('RGB', (w, h), bg_color)

        # Paste with random position and slight scaling
        scale = random.uniform(0.7, 0.95)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = img.resize((new_w, new_h), Image.LANCZOS)
        x = random.randint(0, w - new_w)
        y = random.randint(0, h - new_h)
        bg.paste(resized, (x, y))
        return bg

    def color_temperature(self, img):
        """تغيير درجة حرارة اللون (محاكاة ضوء صناعي/طبيعي)"""
        arr = np.array(img).astype(np.float32)

        temp = random.choice(['warm', 'cool', 'neutral'])
        if temp == 'warm':
            arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.15, 0, 255)  # أحمر
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.85, 0, 255)  # أزرق
        elif temp == 'cool':
            arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.85, 0, 255)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.15, 0, 255)

        return Image.fromarray(arr.astype(np.uint8))

    def jpeg_compression(self, img):
        """ضغط JPEG (محاكاة حفظ/إرسال الصورة)"""
        import io
        quality = random.randint(30, 85)
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer).copy()

    def elastic_transform(self, img):
        """تشويه مرن (محاكاة سطح غير مستوٍ)"""
        arr = np.array(img)
        h, w = arr.shape[:2]

        alpha = random.randint(5, 20)
        sigma = random.uniform(3, 6)

        dx = np.random.uniform(-alpha, alpha, (h, w)).astype(np.float32)
        dy = np.random.uniform(-alpha, alpha, (h, w)).astype(np.float32)

        # Smooth
        dx = cv2.GaussianBlur(dx, (0, 0), sigma)
        dy = cv2.GaussianBlur(dy, (0, 0), sigma)

        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        result = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 235))
        return Image.fromarray(result)

    def combined_realistic(self, img):
        """توليفة واقعية من عدة تحويلات"""
        transforms = random.sample([
            self.rotate_random,
            self.perspective_warp,
            self.brightness_change,
            self.contrast_change,
            self.sharpness_change,
            self.camera_noise,
            self.color_temperature,
            self.vignette,
            self.crop_random,
        ], k=random.randint(3, 5))

        result = img.copy()
        for t in transforms:
            try:
                result = t(result)
            except:
                pass
        return result


def generate_augmented_dataset(augmentor, images_per_original=200, test_images=3):
    """توليد مجموعة بيانات مكبرة بالكامل"""

    # تنظيف المجلدات
    for d in [TRAIN_DIR, TEST_DIR]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # قائمة التحويلات مع أوزان
    augmentation_pipeline = [
        # (دالة, عدد مرات التطبيق, وصف)
        (augmentor.rotate_random, 15, "تدوير عشوائي"),
        (augmentor.rotate_90_180_270, 8, "تدوير 90/180/270"),
        (augmentor.flip_horizontal, 10, "قلب أفقي"),
        (augmentor.flip_vertical, 5, "قلب عمودي"),
        (augmentor.perspective_warp, 20, "منظور"),
        (augmentor.perspective_warp_extreme, 12, "منظور شديد"),
        (augmentor.brightness_change, 15, "سطوع"),
        (augmentor.contrast_change, 12, "تباين"),
        (augmentor.saturation_change, 10, "تشبع"),
        (augmentor.sharpness_change, 8, "حدة"),
        (augmentor.motion_blur, 10, "ضبابية حركة"),
        (augmentor.gaussian_blur, 8, "ضبابية غاوسية"),
        (augmentor.camera_noise, 12, "ضوضاء كاميرا"),
        (augmentor.zoom_in, 10, "تقريب"),
        (augmentor.zoom_out, 8, "تبعيد"),
        (augmentor.crop_random, 10, "قص"),
        (augmentor.add_shadow, 8, "ظل"),
        (augmentor.uneven_lighting, 10, "إضاءة غير متساوية"),
        (augmentor.vignette, 8, "حواف داكنة"),
        (augmentor.add_background, 12, "خلفية مختلفة"),
        (augmentor.color_temperature, 10, "درجة حرارة اللون"),
        (augmentor.jpeg_compression, 8, "ضغط JPEG"),
        (augmentor.elastic_transform, 8, "تشويه مرن"),
        (augmentor.combined_realistic, 25, "توليفة واقعية"),
    ]

    total_augmented = 0
    total_categories = 0

    for category in CATEGORIES:
        cat_raw_dir = RAW_DIR / category
        if not cat_raw_dir.exists() or not list(cat_raw_dir.iterdir()):
            logger.info(f"  تخطي {category} (لا توجد صور)")
            continue

        cat_train_dir = TRAIN_DIR / category
        cat_test_dir = TEST_DIR / category
        cat_train_dir.mkdir(parents=True, exist_ok=True)
        cat_test_dir.mkdir(parents=True, exist_ok=True)

        raw_images = sorted([f for f in cat_raw_dir.iterdir()
                           if f.suffix.lower() in ('.jpg', '.jpeg', '.png')])

        img_idx = 0
        cat_augmented = 0

        for raw_path in raw_images:
            try:
                img = Image.open(raw_path).convert('RGB')
                w, h = img.size

                # Standardize size
                target_size = (512, 256)
                if h > w:
                    target_size = (256, 512)
                img = img.resize(target_size, Image.LANCZOS)

                # Save 1 original to test
                test_path = cat_test_dir / f"test_{img_idx:04d}.jpg"
                img_resized = img.resize(augmentor.output_size, Image.LANCZOS)
                img_resized.save(test_path, quality=95)

                # Save 1 original to train
                train_orig = cat_train_dir / f"orig_{img_idx:04d}.jpg"
                img_resized.save(train_orig, quality=95)
                cat_augmented += 1

                # Generate augmented versions
                aug_idx = 0
                for aug_func, count, desc in augmentation_pipeline:
                    for _ in range(count):
                        aug_img = aug_func(img.copy())
                        # Resize to output
                        if aug_img.size != augmentor.output_size:
                            aug_img = aug_img.resize(augmentor.output_size, Image.LANCZOS)

                        aug_path = cat_train_dir / f"aug_{img_idx:04d}_{aug_idx:05d}.jpg"
                        aug_img.save(aug_path, quality=92)
                        cat_augmented += 1
                        aug_idx += 1

                        if cat_augmented >= images_per_original:
                            break
                    if cat_augmented >= images_per_original:
                        break

                img_idx += 1
                if cat_augmented >= images_per_original:
                    break

            except Exception as e:
                logger.warning(f"  خطأ في {raw_path.name}: {e}")

        total_augmented += cat_augmented
        total_categories += 1
        n_test = len(list(cat_test_dir.iterdir()))
        logger.info(f"  {category}: {cat_augmented} تدريب, {n_test} اختبار")

    logger.info(f"\n{'='*50}")
    logger.info(f"المجموع: {total_augmented} صورة تدريب")
    logger.info(f"الفئات: {total_categories}")
    logger.info(f"Train: {TRAIN_DIR}")
    logger.info(f"Test: {TEST_DIR}")

    return total_augmented


def main():
    logger.info("=" * 50)
    logger.info("مُعزز البيانات الواقعي - Realistic Data Augmentation")
    logger.info("محاكاة ظروف التصوير الحقيقي بالكاميرا")
    logger.info("=" * 50)

    augmentor = RealisticAugmentor(output_size=(224, 224))

    total = generate_augmented_dataset(augmentor, images_per_original=200, test_images=3)

    logger.info(f"\nتم إنشاء {total} صورة بنجاح!")
    logger.info("جاهز لتدريب YOLOv8")


if __name__ == "__main__":
    main()
