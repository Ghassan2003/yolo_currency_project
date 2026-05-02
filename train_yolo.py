#!/usr/bin/env python3
"""
تدريب نموذج YOLOv8 لتصنيف العملات السورية
Train YOLOv8 classification model for Syrian currency
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
TRAIN_DIR = BASE_DIR / "data" / "train"
TEST_DIR = BASE_DIR / "data" / "test"
MODEL_DIR = BASE_DIR / "model"

def train_yolo():
    print("=" * 50)
    print("تدريب نموذج YOLOv8-cls لتصنيف العملات السورية")
    print("=" * 50)

    # استخدام yolov8n-cls (الأصغر والأسرع للهاتف/الراسبري)
    model = YOLO("yolov8n-cls.pt")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # تدريب
    results = model.train(
        data=str(TRAIN_DIR),
        epochs=50,
        imgsz=224,
        batch=64,
        lr0=0.005,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        warmup_momentum=0.5,
        optimizer="AdamW",
        augment=True,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=20.0,
        translate=0.1,
        scale=0.3,
        flipud=0.3,
        fliplr=0.3,
        mixup=0.1,
        dropout=0.2,
        patience=15,
        project=str(MODEL_DIR),
        name="currency_cls",
        exist_ok=True,
        pretrained=True,
        verbose=True,
        device="cpu",
        workers=0,
        seed=42,
    )

    print("\n" + "=" * 50)
    print("تم التدريب بنجاح!")
    print(f"أفضل نموذج: {MODEL_DIR / 'currency_cls' / 'weights' / 'best.pt'}")
    print(f"آخر نموذج: {MODEL_DIR / 'currency_cls' / 'weights' / 'last.pt'}")

    # تقييم
    print("\nتقييم النموذج...")
    metrics = model.val()
    print(f"الدقة (top-1): {metrics.top1:.4f}")
    print(f"الدقة (top-5): {metrics.top5:.4f}")

    return results


def evaluate_model(model_path=None):
    """تقييم النموذج على بيانات الاختبار"""
    if model_path is None:
        best = MODEL_DIR / "currency_cls" / "weights" / "best.pt"
        if not best.exists():
            print("النموذج غير موجود!")
            return
        model_path = str(best)

    model = YOLO(model_path)
    results = model.val()

    print("\n" + "=" * 50)
    print("نتائج التقييم")
    print(f"Top-1 Accuracy: {results.top1:.4f}")
    print(f"Top-5 Accuracy: {results.top5:.4f}")
    print("=" * 50)

    return results


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "train"

    if command == "train":
        train_yolo()
    elif command == "eval":
        model_path = sys.argv[2] if len(sys.argv) > 2 else None
        evaluate_model(model_path)
    else:
        print("الاستخدام:")
        print("  python train.py train   - تدريب النموذج")
        print("  python train.py eval    - تقييم النموذج")
