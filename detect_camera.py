#!/usr/bin/env python3
"""
الكشف الحي بالكاميرا + نطق عربي للمكفوفين
Real-time Camera Detection + Arabic Voice for Blind People
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import time
import threading
import queue
import os

BASE_DIR = Path(__file__).parent

# التسميات العربية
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

# الرقم للنطق
LABELS_NUM = {
    "new_25": "25",
    "new_50": "50",
    "new_100": "100",
    "new_200": "200",
    "new_500": "500",
    "new_1000": "1000",
    "old_50": "50",
    "old_100": "100",
    "old_200": "200",
    "old_500": "500",
    "old_1000": "1000",
    "old_2000": "2000",
    "old_5000": "5000",
    "old_50_2009": "50",
    "old_100_2009": "100",
}


class ArabicSpeaker:
    """محرك النطق العربي"""

    def __init__(self, method='gtts'):
        self.method = method
        self.voice_queue = queue.Queue()
        self.is_speaking = False
        self.last_spoken = ""
        self.last_spoken_time = 0
        self.min_interval = 3.0  # 3 ثوان بين كل نطق

        try:
            if method == 'gtts':
                from gtts import gTTS
                self.gtts = gTTS
                self.temp_dir = Path("/tmp/yolo_currency_voice")
                self.temp_dir.mkdir(parents=True, exist_ok=True)
            elif method == 'pyttsx3':
                import pyttsx3
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', 160)
                self.engine.setProperty('volume', 1.0)
                # Try Arabic voice
                voices = self.engine.getProperty('voices')
                for v in voices:
                    if 'ar' in v.id.lower() or 'arabic' in v.name.lower():
                        self.engine.setProperty('voice', v.id)
                        break
        except ImportError:
            self.method = 'print'

    def speak(self, text):
        """نطق النص"""
        now = time.time()
        if text == self.last_spoken and (now - self.last_spoken_time) < self.min_interval:
            return

        self.last_spoken = text
        self.last_spoken_time = now

        if self.method == 'gtts':
            threading.Thread(target=self._speak_gtts, args=(text,), daemon=True).start()
        elif self.method == 'pyttsx3':
            threading.Thread(target=self._speak_pyttsx3, args=(text,), daemon=True).start()
        else:
            print(f"[نطق] {text}")

    def _speak_gtts(self, text):
        try:
            temp_file = self.temp_dir / f"voice_{int(time.time()*1000)}.mp3"
            tts = self.gtts(text=text, lang='ar')
            tts.save(str(temp_file))

            # Play using system command
            os.system(f"mpg123 -q {temp_file} 2>/dev/null || "
                     f"aplay -q {temp_file} 2>/dev/null || "
                     f"ffplay -nodisp -autoexit -loglevel quiet {temp_file} 2>/dev/null")
            temp_file.unlink(missing_ok=True)
        except Exception as e:
            print(f"[خطأ نطق] {e}")

    def _speak_pyttsx3(self, text):
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"[خطأ نطق] {e}")


class CurrencyDetector:
    """كاشف العملات السورية بالكاميرا الحية"""

    def __init__(self, model_path, confidence=0.5):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.speaker = ArabicSpeaker(method='gtts')

        # إعدادات العرض
        self.display_size = (800, 600)
        self.colors = {
            'new': (0, 200, 0),    # أخضر للجديدة
            'old': (0, 150, 255),  # برتقالي للقديمة
        }

        self.last_detection = ""
        self.detection_count = 0
        self.fps = 0

    def process_frame(self, frame):
        """معالجة إطار واحد"""
        # تحويل BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # تشغيل YOLO
        results = self.model(rgb, verbose=False)

        h, w = frame.shape[:2]
        display = frame.copy()

        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'probs') and result.probs is not None:
                top1_idx = result.probs.top1
                top1_conf = result.probs.top1conf.item()
                top1_class = result.names[top1_idx]

                if top1_conf >= self.confidence:
                    label_ar = LABELS_AR.get(top1_class, top1_class)
                    num = LABELS_NUM.get(top1_class, "")

                    # تحديد اللون
                    is_new = top1_class.startswith('new')
                    color = self.colors['new'] if is_new else self.colors['old']
                    series = "جديدة" if is_new else "قديمة"

                    # رسم المعلومات على الصورة
                    y_pos = 40
                    # الخلفية
                    cv2.rectangle(display, (0, 0), (w, 120), (0, 0, 0), -1)

                    # خط 1: الفئة
                    text = f"{num} ليرة سورية - {series}"
                    cv2.putText(display, text, (20, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                    # خط 2: الثقة
                    text2 = f"الثقة: {top1_conf*100:.1f}%"
                    cv2.putText(display, text2, (20, y_pos + 35),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # خط 3: بالعربي
                    text3 = label_ar
                    cv2.putText(display, text3, (20, y_pos + 70),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 1)

                    # إطار ملون حول الصورة
                    cv2.rectangle(display, (5, 125), (w-5, h-5), color, 3)

                    # نطق عند تغيير النتيجة
                    if top1_class != self.last_detection:
                        self.detection_count += 1
                        self.speaker.speak(f"{label_ar}")
                    self.last_detection = top1_class

                else:
                    # ثقة منخفضة
                    cv2.rectangle(display, (0, 0), (w, 50), (0, 0, 0), -1)
                    cv2.putText(display, f"ثقة منخفضة: {top1_conf*100:.1f}% - حرك العملة أقرب",
                               (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    self.last_detection = ""
            else:
                self._draw_no_detection(display, w, h)
        else:
            self._draw_no_detection(display, w, h)

        return display

    def _draw_no_detection(self, display, w, h):
        cv2.rectangle(display, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.putText(display, "ضع العملة أمام الكاميرا",
                   (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 255), 2)
        self.last_detection = ""

    def run_camera(self, camera_id=0):
        """تشغيل الكاميرا الحية"""
        print("=" * 50)
        print("كاشف العملات السورية - YOLOv8")
        print("للمكفوفين - نطق عربي")
        print("=" * 50)
        print("اضغط 'q' للخروج")
        print("اضغط 's' للكشف عن صورة واحدة")
        print("اضغط 'r' لإعادة النطق")
        print("اضغط 'c' لالتقاط صورة وحفظها")
        print("=" * 50)

        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print("خطأ: لا يمكن فتح الكاميرا!")
            print("جاري تشغيل وضع الصور...")
            self.run_image_mode()
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        frame_count = 0
        fps_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            current_time = time.time()
            if current_time - fps_time >= 1.0:
                self.fps = frame_count / (current_time - fps_time)
                frame_count = 0
                fps_time = current_time

            # معالجة
            display = self.process_frame(frame)

            # رسم FPS
            cv2.putText(display, f"FPS: {self.fps:.0f}",
                       (display.shape[1] - 120, display.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # عرض
            display = cv2.resize(display, self.display_size)
            cv2.imshow("Syrian Currency Detector - YOLOv8", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self._single_detection(frame)
            elif key == ord('r'):
                if self.last_detection:
                    label = LABELS_AR.get(self.last_detection, self.last_detection)
                    self.speaker.speak(label)
            elif key == ord('c'):
                save_path = BASE_DIR / "captured.jpg"
                cv2.imwrite(str(save_path), frame)
                print(f"تم حفظ الصورة: {save_path}")

        cap.release()
        cv2.destroyAllWindows()

    def run_image_mode(self, image_path=None):
        """تشغيل على صورة واحدة"""
        if image_path is None:
            # Test on augmented images
            test_dir = BASE_DIR / "data" / "test"
            if not test_dir.exists():
                print("لا توجد صور اختبار!")
                return

            test_images = list(test_dir.rglob("*.jpg"))
            if not test_images:
                print("لا توجد صور اختبار!")
                return

            print(f"اختبار على {len(test_images)} صورة...")
            correct = 0
            total = 0

            for img_path in test_images:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = self.model(rgb, verbose=False)

                if results and len(results) > 0:
                    result = results[0]
                    if hasattr(result, 'probs') and result.probs is not None:
                        pred = result.names[result.probs.top1]
                        true_class = img_path.parent.name
                        conf = result.probs.top1conf.item()
                        total += 1
                        if pred == true_class:
                            correct += 1

                        label = LABELS_AR.get(pred, pred)
                        status = "✓" if pred == true_class else "✗"
                        print(f"  {status} {img_path.parent.name:16s} -> {pred:16s} ({conf:.1%}) {label}")

            if total > 0:
                print(f"\nالدقة: {correct}/{total} = {100*correct/total:.1f}%")

            return

        # Single image
        img = cv2.imread(image_path)
        if img is None:
            print(f"لا يمكن فتح: {image_path}")
            return

        display = self.process_frame(img)
        display = cv2.resize(display, self.display_size)
        cv2.imshow("Detection", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def _single_detection(self, frame):
        """كشف واحد"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, verbose=False)

        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, 'probs') and result.probs is not None:
                pred = result.names[result.probs.top1]
                conf = result.probs.top1conf.item()
                label = LABELS_AR.get(pred, pred)
                print(f"\nالنتيجة: {label} (ثقة: {conf:.1%})")
                self.speaker.speak(label)


def main():
    import sys

    # المسار الافتراضي للنموذج
    model_path = BASE_DIR / "model" / "currency_cls" / "weights" / "best.pt"

    # تحقق من وجود النموذج
    if not model_path.exists():
        print(f"النموذج غير موجود: {model_path}")
        print("جاري البحث عن نموذج بديل...")

        # Try to find any .pt file
        pt_files = list(BASE_DIR.rglob("*.pt"))
        if pt_files:
            model_path = pt_files[0]
            print(f"تم العثور على: {model_path}")
        else:
            print("خطأ: لا يوجد نموذج مدرب!")
            print("شغّل أولاً: python train_yolo.py train")
            sys.exit(1)

    print(f"تحميل النموذج: {model_path}")
    detector = CurrencyDetector(str(model_path), confidence=0.5)

    # تشغيل
    if len(sys.argv) > 1:
        if sys.argv[1] == 'test':
            img_path = sys.argv[2] if len(sys.argv) > 2 else None
            detector.run_image_mode(img_path)
        elif sys.argv[1] == 'camera':
            cam_id = int(sys.argv[2]) if len(sys.argv) > 2 else 0
            detector.run_camera(cam_id)
    else:
        # الافتراضي: اختبار الصور أولاً ثم الكاميرا
        detector.run_image_mode()
        print("\n" + "=" * 50)
        detector.run_camera(0)


if __name__ == "__main__":
    main()
