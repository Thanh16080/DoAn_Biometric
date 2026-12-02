import os
import shutil

# Đường dẫn (hãy đảm bảo SOURCE_DIR là đường dẫn đến thư mục image gốc của bạn)
SOURCE_DIR = r"C:\Users\ADMIN\Downloads\NUPT-FPV-main\NUPT-FPV-main\image" 
DEST_DIR = r"Mini_NUPT_Dataset"

target_ids = ['001', '002', '003', '004', '005']
new_student_ids = ['230001', '230002', '230003', '230004', '230005']

for i, student_id in enumerate(new_student_ids):
    old_id = target_ids[i]
    # Gộp vân tay
    for session in ['Session1', 'Session2']:
        src = os.path.join(SOURCE_DIR, session, 'fingerprint', old_id)
        dst = os.path.join(DEST_DIR, 'fingerprint', student_id)
        if os.path.exists(src):
            files = os.listdir(src)
            for f in files:
                shutil.copy(os.path.join(src, f), os.path.join(dst, f))
            print(f"Đã copy {len(files)} ảnh vân tay từ {session} vào {dst}")
            
    # Gộp tĩnh mạch
    for session in ['Session1', 'Session2']:
        src = os.path.join(SOURCE_DIR, session, 'fingerVein', old_id)
        dst = os.path.join(DEST_DIR, 'fingervein', student_id)
        if os.path.exists(src):
            files = os.listdir(src)
            for f in files:
                shutil.copy(os.path.join(src, f), os.path.join(dst, f))
            print(f"Đã copy {len(files)} ảnh tĩnh mạch từ {session} vào {dst}")