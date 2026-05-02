#!/usr/bin/env python3
"""
تحميل صور العملات السورية من الموقع الرسمي للبنك المركزي السوري
Download real Syrian currency images from official Central Bank of Syria
"""

import os
import urllib.request
import time
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw_images"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# الصور الرسمية من البنك المركزي السوري
BANKNOTES = {
    # ===== السلسلة الجديدة 2025 =====
    "new_25": {
        "label": "25 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767349759_4453279133.jpg",
            "https://cb.gov.sy/downloads/files/1767349506.JPG",
        ]
    },
    "new_50": {
        "label": "50 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767349977_4723029872.jpg",
            "https://cb.gov.sy/downloads/files/1767350075.JPG",
        ]
    },
    "new_100": {
        "label": "100 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767351479_2728194459.jpg",
            "https://cb.gov.sy/downloads/files/1767351729.JPG",
        ]
    },
    "new_200": {
        "label": "200 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767350795_4009268889.jpg",
            "https://cb.gov.sy/downloads/files/1767350900.JPG",
        ]
    },
    "new_500": {
        "label": "500 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767352593_4146669022.jpg",
            "https://cb.gov.sy/downloads/files/1767352754.JPG",
        ]
    },
    "new_1000": {
        "label": "1000 ليرة سورية - جديدة 2025",
        "images": [
            "https://cb.gov.sy/downloads/files/1767348607_9877868979.png",
            "https://cb.gov.sy/downloads/files/1767348504.PNG",
        ]
    },
    # ===== السلسلة القديمة =====
    "old_50": {
        "label": "50 ليرة سورية - قديمة 2018",
        "images": [
            "https://cb.gov.sy/downloads/files/1647251856.JPG",
            "https://cb.gov.sy/downloads/files/1647251856.JPG",
        ]
    },
    "old_100": {
        "label": "100 ليرة سورية - قديمة 2019",
        "images": [
            "https://cb.gov.sy/downloads/files/1646734741_8392590917.jpg",
            "https://cb.gov.sy/downloads/files/1683703313.JPG",
        ]
    },
    "old_200": {
        "label": "200 ليرة سورية - قديمة 2009",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494114_347223442.jpg",
            "https://cb.gov.sy/downloads/files/1616494112_07f525377ee1419ae13180dda508bbcf5664f3578e500a27.jpg",
        ]
    },
    "old_500": {
        "label": "500 ليرة سورية - قديمة 2013",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494159_372913416.jpg",
            "https://cb.gov.sy/downloads/files/1616494157_a31e07d257203e34534711d00289b93382b309d8f1eb3ac6.jpg",
        ]
    },
    "old_1000": {
        "label": "1000 ليرة سورية - قديمة 2013",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494214_66570165.jpg",
            "https://cb.gov.sy/downloads/files/1616494212_b6a4602eaffcaf7943d93e16d49ed7254c7d2be007fc5b1a.jpg",
        ]
    },
    "old_2000": {
        "label": "2000 ليرة سورية - قديمة 2017",
        "images": [
            "https://cb.gov.sy/downloads/files/1646735648_1169813144.jpg",
            "https://cb.gov.sy/downloads/files/1646735665.JPG",
        ]
    },
    "old_5000": {
        "label": "5000 ليرة سورية - قديمة 2019",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494350_517801423.jpg",
            "https://cb.gov.sy/downloads/files/1616494348_ae01e2fae8ad9bf3c3b30e44ed3857ecf183bb72c3e075c6.jpg",
        ]
    },
    "old_50_2009": {
        "label": "50 ليرة سورية - قديمة 2009",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494023_638204347.jpg",
            "https://cb.gov.sy/downloads/files/1616494022_751fbd54aeaaf17435023f9dd385398ae291a61231cfbb5b.jpg",
        ]
    },
    "old_100_2009": {
        "label": "100 ليرة سورية - قديمة 2009",
        "images": [
            "https://cb.gov.sy/downloads/files/1616494060_495553992.jpg",
            "https://cb.gov.sy/downloads/files/1683703592.JPG",
        ]
    },
}


def download_image(url, save_path, retries=3):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'image/*,*/*;q=0.8',
        'Referer': 'https://cb.gov.sy/',
    }
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                if len(data) < 5000:
                    continue
                with open(save_path, 'wb') as f:
                    f.write(data)
                return True
        except Exception as e:
            logger.warning(f"  المحاولة {attempt+1} فشلت: {e}")
            time.sleep(2)
    return False


def main():
    logger.info("=" * 50)
    logger.info("تحميل صور العملات السورية - البنك المركزي")
    logger.info("=" * 50)

    downloaded = 0
    failed = 0

    for category, info in BANKNOTES.items():
        cat_dir = RAW_DIR / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"\n{info['label']}")

        for idx, url in enumerate(info['images']):
            ext = Path(url).suffix.lower()
            if ext in ('.jpeg',): ext = '.jpg'
            if ext == '.png': ext = '.png'

            save_path = cat_dir / f"original_{idx+1}{ext}"

            if save_path.exists():
                logger.info(f"  ✓ موجود مسبقاً: original_{idx+1}{ext}")
                downloaded += 1
                continue

            if download_image(url, save_path):
                logger.info(f"  ✓ تم التحميل: original_{idx+1}{ext}")
                downloaded += 1
            else:
                logger.error(f"  ✗ فشل التحميل: {url}")
                failed += 1

    logger.info(f"\n{'='*50}")
    logger.info(f"تم تحميل: {downloaded} | فشل: {failed}")
    logger.info(f"المسار: {RAW_DIR}")

    # Verify
    total = 0
    for cat in RAW_DIR.iterdir():
        if cat.is_dir():
            n = len(list(cat.iterdir()))
            total += n
            logger.info(f"  {cat.name}: {n} صور")
    logger.info(f"المجموع: {total} صورة أصلية")


if __name__ == "__main__":
    main()
