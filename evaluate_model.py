"""
evaluate_model.py
Automated Batch Evaluation for Multimodal Biometric System (Fingerprint + Finger Vein)
Evaluates FAR and FRR at multiple thresholds using NUPT-FPV dataset.

Usage: python evaluate_model.py
"""

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from itertools import combinations
import matplotlib.pyplot as plt
from tabulate import tabulate

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_PATH = 'biometric_model.h5'
DATA_DIR = './Mini_NUPT_Dataset'
CLASSES = ['230001', '230002', '230003', '230004', '230005']
IMG_SIZE = (224, 224)
THRESHOLDS = [0.70, 0.80, 0.90]
NUM_SAMPLES_PER_CLASS = 5   # Số ảnh mỗi loại (FP + FV) mỗi ID để đánh giá
RANDOM_SEED = 42

# ============================================================
# 1. DATA LOADING
# ============================================================
def load_image_paths():
    """Đọc danh sách đường dẫn ảnh vân tay và tĩnh mạch cho từng ID."""
    fp_paths = {}
    fv_paths = {}
    for student_id in CLASSES:
        fp_dir = os.path.join(DATA_DIR, 'fingerprint', student_id)
        fv_dir = os.path.join(DATA_DIR, 'fingervein', student_id)
        fp_paths[student_id] = sorted([
            os.path.join(fp_dir, f) for f in os.listdir(fp_dir)
            if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))
        ])
        fv_paths[student_id] = sorted([
            os.path.join(fv_dir, f) for f in os.listdir(fv_dir)
            if f.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg'))
        ])
        print(f"   ID {student_id}: {len(fp_paths[student_id])} FP, {len(fv_paths[student_id])} FV ảnh")
    return fp_paths, fv_paths


def preprocess_image(path):
    """Đọc ảnh, resize về (224,224) và chuẩn hóa pixel về [0,1]."""
    img = load_img(path, target_size=IMG_SIZE)
    arr = img_to_array(img) / 255.0
    return arr


# ============================================================
# 2. INFERENCE
# ============================================================
def predict_score(model, fp_path, fv_path):
    """
    Đưa cặp ảnh (vân tay, tĩnh mạch) qua mô hình.
    Trả về Matching Score = max(softmax probability) trong [0, 1].
    """
    fp_img = preprocess_image(fp_path)
    fv_img = preprocess_image(fv_path)
    pred = model.predict(
        [np.expand_dims(fp_img, axis=0), np.expand_dims(fv_img, axis=0)],
        verbose=0
    )
    return float(np.max(pred))  # Confidence score


# ============================================================
# 3. PAIR GENERATION
# ============================================================
def generate_pairs(fp_paths, fv_paths, num_samples=5):
    """
    Sinh 2 danh sách:
      - Genuine pairs: ảnh FP và FV của cùng một ID
      - Impostor pairs: ảnh FP của ID A và FV của ID B (A != B)
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Lấy mẫu ngẫu nhiên num_samples ảnh mỗi loại cho mỗi ID
    sampled_fp = {}
    sampled_fv = {}
    for sid in CLASSES:
        sampled_fp[sid] = random.sample(fp_paths[sid], min(num_samples, len(fp_paths[sid])))
        sampled_fv[sid] = random.sample(fv_paths[sid], min(num_samples, len(fv_paths[sid])))

    # --- Genuine pairs ---
    genuine_pairs = []  # (fp_path, fv_path, student_id)
    for sid in CLASSES:
        for fp in sampled_fp[sid]:
            for fv in sampled_fv[sid]:
                genuine_pairs.append((fp, fv, sid))

    # --- Impostor pairs ---
    impostor_pairs = []  # (fp_path, fv_path, id_fp, id_fv)
    id_pairs = list(combinations(CLASSES, 2))
    for id1, id2 in id_pairs:
        # FP của id1 + FV của id2
        for fp in sampled_fp[id1]:
            for fv in sampled_fv[id2]:
                impostor_pairs.append((fp, fv, id1, id2))
        # FP của id2 + FV của id1
        for fp in sampled_fp[id2]:
            for fv in sampled_fv[id1]:
                impostor_pairs.append((fp, fv, id2, id1))

    return genuine_pairs, impostor_pairs


# ============================================================
# 4. EVALUATION METRICS
# ============================================================
def evaluate_at_threshold(genuine_scores, impostor_scores, threshold):
    """
    Tính FAR và FRR tại một ngưỡng threshold cho trước.

    FAR = Số Impostor pairs bị Accept / Tổng số Impostor pairs
    FRR = Số Genuine pairs bị Reject  / Tổng số Genuine pairs
    """
    # False Accept: impostor pair có score >= threshold
    false_accepts = sum(1 for s in impostor_scores if s >= threshold)
    far = false_accepts / len(impostor_scores) if impostor_scores else 0.0

    # False Reject: genuine pair có score < threshold
    false_rejects = sum(1 for s in genuine_scores if s < threshold)
    frr = false_rejects / len(genuine_scores) if genuine_scores else 0.0

    return far * 100.0, frr * 100.0  # Trả về phần trăm


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("  AUTOMATED BATCH EVALUATION - Multimodal Biometric System")
    print("  (Fingerprint + Finger Vein Fusion with MobileNet)")
    print("=" * 60)

    # --- Load model ---
    print("\n[1/5] Loading AI model...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found! Train the model first with train_ai.py")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"       Model loaded from '{MODEL_PATH}'")

    # --- Load image paths ---
    print("\n[2/5] Loading dataset from Mini_NUPT_Dataset...")
    fp_paths, fv_paths = load_image_paths()

    # --- Generate pairs ---
    print(f"\n[3/5] Generating pairs (sampling {NUM_SAMPLES_PER_CLASS} images per class)...")
    genuine_pairs, impostor_pairs = generate_pairs(fp_paths, fv_paths, NUM_SAMPLES_PER_CLASS)
    print(f"       Genuine pairs : {len(genuine_pairs)}")
    print(f"       Impostor pairs: {len(impostor_pairs)}")

    # --- Run inference ---
    print("\n[4/5] Running inference on all pairs...")

    print("       -> Genuine pairs...")
    genuine_scores = []
    for i, (fp, fv, sid) in enumerate(genuine_pairs, 1):
        score = predict_score(model, fp, fv)
        genuine_scores.append(score)
        if i % 25 == 0 or i == len(genuine_pairs):
            print(f"          [{i}/{len(genuine_pairs)}]")

    print("       -> Impostor pairs...")
    impostor_scores = []
    for i, (fp, fv, id1, id2) in enumerate(impostor_pairs, 1):
        score = predict_score(model, fp, fv)
        impostor_scores.append(score)
        if i % 50 == 0 or i == len(impostor_pairs):
            print(f"          [{i}/{len(impostor_pairs)}]")

    # --- Evaluate at thresholds ---
    print("\n[5/5] Computing FAR and FRR at each threshold...")
    results = []
    for thresh in THRESHOLDS:
        far, frr = evaluate_at_threshold(genuine_scores, impostor_scores, thresh)
        results.append({
            'Threshold': thresh,
            'FAR (%)': round(far, 2),
            'FRR (%)': round(frr, 2)
        })
        print(f"       Threshold = {thresh:.2f}  ->  FAR = {far:6.2f}%  |  FRR = {frr:6.2f}%")

    # --- Build result table ---
    df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("  FINAL EVALUATION REPORT")
    print("=" * 60)
    print(tabulate(df, headers='keys', tablefmt='grid', showindex=False))
    print("=" * 60)

    # --- Save CSV ---
    csv_path = 'evaluation_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n  [SAVED] {csv_path}")

    # --- Plot FAR/FRR curve ---
    plt.figure(figsize=(9, 6))
    plt.plot(df['Threshold'], df['FAR (%)'], 'ro-', label='FAR (%)',
             linewidth=2, markersize=10, markerfacecolor='red')
    plt.plot(df['Threshold'], df['FRR (%)'], 'bs-', label='FRR (%)',
             linewidth=2, markersize=10, markerfacecolor='blue')
    plt.xlabel('Decision Threshold', fontsize=13)
    plt.ylabel('Error Rate (%)', fontsize=13)
    plt.title('FAR vs FRR at Different Thresholds\n(Multimodal Biometric System)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(THRESHOLDS, fontsize=11)
    plt.yticks(fontsize=11)
    plt.ylim(0, 105)

    # Annotate points
    for _, row in df.iterrows():
        plt.annotate(f'({row["Threshold"]:.2f}, {row["FAR (%)"]:.2f}%)',
                     (row['Threshold'], row['FAR (%)']),
                     textcoords="offset points", xytext=(10, 10),
                     fontsize=9, color='red')
        plt.annotate(f'({row["Threshold"]:.2f}, {row["FRR (%)"]:.2f}%)',
                     (row['Threshold'], row['FRR (%)']),
                     textcoords="offset points", xytext=(10, -15),
                     fontsize=9, color='blue')

    png_path = 'far_frr_curve.png'
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    print(f"  [SAVED] {png_path}")

    plt.show()
    print("\n  Evaluation complete!")


if __name__ == '__main__':
    main()