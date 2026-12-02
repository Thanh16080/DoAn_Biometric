import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

print("Đang khởi động TensorFlow và chuẩn bị dữ liệu...")

# 1. Cấu hình cơ bản
DATA_DIR = "./Mini_NUPT_Dataset"
CLASSES = ['230001', '230002', '230003', '230004', '230005']
NUM_CLASSES = len(CLASSES)
IMG_SIZE = (224, 224) # Kích thước chuẩn của MobileNet

# 2. Hàm đọc và ghép cặp dữ liệu (Data Loader)
def load_paired_data():
    X_fingerprint = []
    X_fingervein = []
    Y_labels = []

    for label_idx, student_id in enumerate(CLASSES):
        fp_dir = os.path.join(DATA_DIR, 'fingerprint', student_id)
        fv_dir = os.path.join(DATA_DIR, 'fingervein', student_id)
        
        # Lấy danh sách file ảnh
        fp_files = sorted(os.listdir(fp_dir))
        fv_files = sorted(os.listdir(fv_dir))
        
        # Bắt cặp ảnh Vân tay và Tĩnh mạch
        min_len = min(len(fp_files), len(fv_files))
        
        for i in range(min_len):
            # Xử lý ảnh Vân tay
            img_fp = load_img(os.path.join(fp_dir, fp_files[i]), target_size=IMG_SIZE)
            X_fingerprint.append(img_to_array(img_fp) / 255.0) # Chuẩn hóa pixel về [0, 1]
            
            # Xử lý ảnh Tĩnh mạch
            img_fv = load_img(os.path.join(fv_dir, fv_files[i]), target_size=IMG_SIZE)
            X_fingervein.append(img_to_array(img_fv) / 255.0)
            
            Y_labels.append(label_idx)
            
    return np.array(X_fingerprint), np.array(X_fingervein), np.array(Y_labels)

X_fp, X_fv, Y = load_paired_data()
print(f"Đã load thành công {len(Y)} cặp ảnh vân tay & tĩnh mạch!")

# 3. Xây dựng Kiến trúc Multimodal Fusion với MobileNetV2
def build_fusion_model():
    # Lấy "bộ não" MobileNetV2 có sẵn (Transfer Learning)
    backbone = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    backbone.trainable = False # Đóng băng các lớp gốc để train siêu tốc
    
    # Nhánh 1: Đầu vào Vân tay
    input_fp = Input(shape=(224, 224, 3), name="input_fingerprint")
    feat_fp = backbone(input_fp)
    feat_fp = GlobalAveragePooling2D()(feat_fp)
    
    # Nhánh 2: Đầu vào Tĩnh mạch
    input_fv = Input(shape=(224, 224, 3), name="input_fingervein")
    feat_fv = backbone(input_fv)
    feat_fv = GlobalAveragePooling2D()(feat_fv)
    
    # TẦNG FUSION: Trộn 2 đặc trưng lại với nhau
    merged_features = Concatenate()([feat_fp, feat_fv])
    
    # Lớp ẩn và Lớp phân loại
    x = Dense(128, activation='relu')(merged_features)
    output_layer = Dense(NUM_CLASSES, activation='softmax', name="output_class")(x)
    
    # Đóng gói mô hình
    model = Model(inputs=[input_fp, input_fv], outputs=output_layer)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_fusion_model()
model.summary()

# 4. Tiến hành Huấn luyện (Training)
print("\n>>> BẮT ĐẦU HUẤN LUYỆN AI MÔ PHỎNG THỰC TẾ <<<")
history = model.fit(
    x=[X_fp, X_fv], # Truyền 2 luồng ảnh vào cùng lúc
    y=Y,
    epochs=15,      # Chạy 15 vòng (khoảng 1-2 phút)
    batch_size=8,
    validation_split=0.2 # Trích 20% dữ liệu để tự kiểm tra
)

# 5. Lưu mô hình lại để Web sử dụng
model.save('biometric_model.h5')
print("\n>>> HOÀN TẤT! Mô hình đã được lưu thành file 'biometric_model.h5' <<<")