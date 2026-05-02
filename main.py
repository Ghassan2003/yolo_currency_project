#!/usr/bin/env python3
"""
===============================================
نظام تصنيف العملات السورية - YOLOv8
للمكفوفين - كشف حي بالكاميرا + نطق عربي
===============================================

الاستخدام:
    python main.py setup       - تحميل الصور + إنشاء البيانات
    python main.py train       - تدريب النموذج
    python main.py test        - اختبار على الصور
    python main.py camera      - تشغيل الكاميرا الحية
    python main.py demo        - عرض تجريبي (اختبار + كاميرا)
    python main.py evaluate    - تقييم مفصل
"""

import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent


def run_command(cmd, description):
    """تشغيل أمر"""
    print(f"\n{'='*60}")
    print(f"  {description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=str(BASE_DIR))
    return result.returncode


def setup():
    """الإعداد الكامل: تحميل + تحويلات"""
    print("\n" + "=" * 60)
    print("  الخطوة 1: تحميل الصور من البنك المركزي السوري")
    print("=" * 60)
    rc = run_command([sys.executable, "download_images.py"], "تحميل الصور")
    if rc != 0:
        print("خطأ في تحميل الصور!")
        return False

    print("\n" + "=" * 60)
    print("  الخطوة 2: إنشاء تحويلات واقعية محاكاة للكاميرا")
    print("=" * 60)
    rc = run_command([sys.executable, "augment_data.py"], "إنشاء البيانات")
    if rc != 0:
        print("خطأ في إنشاء البيانات!")
        return False

    print("\n" + "=" * 60)
    print("  تم الإعداد بنجاح!")
    print("  شغّل: python main.py train")
    print("=" * 60)
    return True


def train():
    """تدريب النموذج"""
    run_command([sys.executable, "train_yolo.py", "train"], "تدريب YOLOv8")


def test():
    """اختبار على الصور"""
    run_command([sys.executable, "detect_camera.py", "test"], "اختبار النموذج")


def camera():
    """تشغيل الكاميرا"""
    run_command([sys.executable, "detect_camera.py", "camera"], "الكاميرا الحية")


def evaluate():
    """تقييم مفصل"""
    run_command([sys.executable, "train_yolo.py", "eval"], "التقييم المفصل")


def demo():
    """عرض تجريبي"""
    test()
    print("\nهل تريد تشغيل الكاميرا؟ (y/n)")
    # Auto-continue for headless
    print("تشغيل الكاميرا...")
    camera()


def info():
    """عرض معلومات المشروع"""
    print("""
╔══════════════════════════════════════════════════════════╗
║  نظام تصنيف العملات السورية - YOLOv8                    ║
║  Syrian Currency Classification System                     ║
║  للمكفوفين - Real-time Camera + Arabic Voice             ║
╠══════════════════════════════════════════════════════════╣
║                                                           ║
║  الفئات المدعومة (15 فئة):                               ║
║    جديدة 2025: 25, 50, 100, 200, 500, 1000 ليرة         ║
║    قديمة: 50, 100, 200, 500, 1000, 2000, 5000 ليرة       ║
║    متغيرات: 50 (2009), 100 (2009)                        ║
║                                                           ║
║  الميزات:                                                ║
║    ✓ نموذج YOLOv8n-cls (سريع وخفيف)                     ║
║    ✓ 25 تحويل واقعي محاكاة للكاميرا                      ║
║    ✓ كشف حي بالكاميرا                                   ║
║    ✓ نطق عربي للمكفوفين (gTTS / pyttsx3)                ║
║    ✓ يعمل على CPU و GPU                                  ║
║                                                           ║
║  الأوامر:                                                ║
║    python main.py setup      - إعداد البيانات            ║
║    python main.py train      - تدريب النموذج              ║
║    python main.py test       - اختبار                     ║
║    python main.py camera     - تشغيل الكاميرا             ║
║    python main.py evaluate   - تقييم مفصل                 ║
║    python main.py demo       - عرض تجريبي                 ║
║                                                           ║
║  التقنيات المستخدمة:                                      ║
║    - YOLOv8 (Ultralytics)                                ║
║    - OpenCV + PIL                                         ║
║    - gTTS / pyttsx3 (Arabic TTS)                         ║
║    - PyTorch                                              ║
║                                                           ║
╚══════════════════════════════════════════════════════════╝
    """)


def main():
    commands = {
        'setup': setup,
        'train': train,
        'test': test,
        'camera': camera,
        'evaluate': evaluate,
        'demo': demo,
        'info': info,
    }

    if len(sys.argv) < 2:
        info()
        print("الاستخدام: python main.py [الأمر]")
        print(f"الأوامر المتاحة: {', '.join(commands.keys())}")
        return

    cmd = sys.argv[1].lower()
    if cmd in commands:
        commands[cmd]()
    else:
        print(f"أمر غير معروف: {cmd}")
        print(f"الأوامر المتاحة: {', '.join(commands.keys())}")


if __name__ == "__main__":
    main()
