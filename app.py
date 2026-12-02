import os
import tensorflow as tf
import numpy as np
from datetime import date, datetime, time as dt_time
from flask import Flask, jsonify, render_template, request, session, redirect, url_for
from sqlalchemy import and_
from database import db, seed_database, Student, AttendanceSummary
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from datetime import timedelta
# --- CA HỌC (có thể chỉnh sửa tuỳ theo lịch thực tế) ---
SHIFT_START = dt_time(7, 00)
SHIFT_END   = dt_time(9, 00)

# --- TÍCH HỢP AI ---
model = tf.keras.models.load_model('biometric_model.h5')
CLASSES = ['230001', '230002', '230003', '230004', '230005']

def predict_biometric(fp_path, fv_path):
    img1 = img_to_array(load_img(fp_path, target_size=(224, 224))) / 255.0
    img2 = img_to_array(load_img(fv_path, target_size=(224, 224))) / 255.0
    # Dự đoán bằng mô hình đã train
    pred = model.predict([np.expand_dims(img1, 0), np.expand_dims(img2, 0)])
    return CLASSES[np.argmax(pred)], round(float(np.max(pred) * 100), 2)

def create_app():
    app = Flask(__name__)
    app.secret_key = 'super_secret_admin_key'
    basedir = os.path.abspath(os.path.dirname(__file__))
    app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(basedir, "biometric_live.db")}'
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    db.init_app(app)
    with app.app_context():
        seed_database(app)
    register_routes(app)
    return app

def register_routes(app):
    @app.route('/')
    def index():
        return render_template('scanner.html',
                               shift_start=SHIFT_START.strftime('%H:%M'),
                               shift_end=SHIFT_END.strftime('%H:%M'))

    @app.route('/api/check-in', methods=['POST'])
    def check_in():
        # Lấy file ảnh từ form frontend
        fp_file = request.files.get('fingerprint')
        fv_file = request.files.get('fingervein')
        
        if not fp_file or not fv_file:
            return jsonify({"success": False, "message": "Thiếu ảnh sinh trắc học"}), 400

        # Lưu ảnh tạm để AI xử lý
        fp_path = "temp_fp.png"
        fv_path = "temp_fv.png"
        fp_file.save(fp_path)
        fv_file.save(fv_path)

        # GỌI AI DỰ ĐOÁN THẬT
        student_id, confidence_score = predict_biometric(fp_path, fv_path)
        
        # Xóa file tạm
        os.remove(fp_path)
        os.remove(fv_path)

        # Tra cứu thông tin sinh viên từ database dựa trên ID mà AI nhận diện
        student = Student.query.filter_by(student_id=student_id).first()
        if not student:
            return jsonify({"success": False, "message": "Không nhận diện được sinh viên"}), 404

        # Ngưỡng sinh trắc học bảo mật
        if confidence_score < 80.0:
            return jsonify({"success": False, "message": "Sinh trắc học không khớp!", "score": confidence_score})

        # --- THIẾT LẬP MỐC THỜI GIAN ---
        today = date.today()
        now = datetime.now()
        current_time = now.time()
        # Tạo object datetime để có thể cộng trừ giờ
        shift_start_dt = datetime.combine(today, SHIFT_START)
        shift_end_dt = datetime.combine(today, SHIFT_END)

        CHECK_IN_WINDOW_START = (shift_start_dt - timedelta(hours=1)).time()
        CHECK_IN_END = SHIFT_START
        CHECK_OUT_START = SHIFT_END
        CHECK_OUT_END = (shift_end_dt + timedelta(hours=1)).time()

       

     # --- KIỂM TRA BẢN GHI HIỆN TẠI ---
        existing = AttendanceSummary.query.filter_by(
            student_id=student_id, date=today
        ).first()

        # TRƯỜNG HỢP 1: CHƯA CÓ BẢN GHI -> BẮT BUỘC LÀM LOGIC CHECK-IN
        if not existing:
            if current_time < CHECK_IN_WINDOW_START:
                return jsonify({
                    "success": False,
                    "message": f"Chưa đến giờ check-in (Mở cửa từ {CHECK_IN_WINDOW_START.strftime('%H:%M')})",
                    "student_id": student_id,
                    "score": confidence_score,
                }), 400

            if current_time > CHECK_IN_END:
                return jsonify({
                    "success": False,
                    "message": "Đã quá giờ check-in vào lớp!",
                    "student_id": student_id,
                    "score": confidence_score,
                }), 400

            # Thời gian hợp lệ (02:30 - 03:30) -> Tiến hành Check-in
            record = AttendanceSummary(
                student_id=student_id,
                date=today,
                check_in_time=now,
                status='present',
                confidence_score=confidence_score,
            )
            db.session.add(record)
            db.session.commit()

            return jsonify({
                'success': True,
                'message': 'Check-in thành công!',
                'student_name': student.full_name,
                'student_id': student_id,
                'score': confidence_score,
                'action': 'check_in',
            })

        # TRƯỜNG HỢP 2: ĐÃ CÓ BẢN GHI -> BẮT BUỘC LÀM LOGIC CHECK-OUT
        else:
            if existing.check_out_time is not None:
                return jsonify({
                    "success": False,
                    "message": "Bạn đã hoàn thành điểm danh (Check-in & Out) hôm nay!",
                    "student_id": student_id,
                    "score": confidence_score,
                }), 400

            if current_time < CHECK_OUT_START:
                return jsonify({
                    "success": False,
                    "message": f"Chưa hết ca học, không thể check-out sớm! (Vui lòng đợi đến {CHECK_OUT_START.strftime('%H:%M')})",
                    "student_id": student_id,
                    "score": confidence_score,
                }), 400

            if current_time > CHECK_OUT_END:
                return jsonify({
                    "success": False,
                    "message": "Đã quá giờ ca học để cho phép check-out!",
                    "student_id": student_id,
                    "score": confidence_score,
                }), 400

            # Thời gian hợp lệ (04:30 - 05:30) -> Tiến hành Check-out
            existing.check_out_time = now
            db.session.commit()

            return jsonify({
                'success': True,
                'message': 'Check-out thành công! Tạm biệt sinh viên.',
                'student_name': student.full_name,
                'student_id': student_id,
                'score': confidence_score,
                'action': 'check_out',
            })

    @app.route('/dashboard')
    def dashboard():
        return render_template('dashboard.html',
                               shift_start=SHIFT_START.strftime('%H:%M'),
                               shift_end=SHIFT_END.strftime('%H:%M'))

    @app.route('/api/attendance/today')
    def attendance_today():
        today = date.today()
        records = (
            db.session.query(AttendanceSummary, Student.full_name, Student.class_name)
            .join(Student, AttendanceSummary.student_id == Student.student_id)
            .filter(AttendanceSummary.date == today)
            .order_by(AttendanceSummary.check_in_time.asc())
            .all()
        )
        result = []
        for r, full_name, class_name in records:
            result.append({
                'student_id': r.student_id,
                'full_name': full_name,
                'class_name': class_name,
                'check_in_time': r.check_in_time.strftime('%H:%M:%S') if r.check_in_time else None,
                'check_out_time': r.check_out_time.strftime('%H:%M:%S') if r.check_out_time else None,
                'status': r.status,
                'confidence_score': r.confidence_score,
            })
        return jsonify(result)

    # ------------------------------------------------------------------
    # ADMIN LOGIN
    # ------------------------------------------------------------------
    @app.route('/admin/login', methods=['GET', 'POST'])
    def admin_login():
        if request.method == 'POST':
            username = request.form.get('username', '')
            password = request.form.get('password', '')
            if username == 'admin' and password == 'admin123':
                session['admin_logged_in'] = True
                return redirect(url_for('admin_students'))
            return render_template('admin_login.html', error='Sai tài khoản hoặc mật khẩu!')
        return render_template('admin_login.html', error=None)

    @app.route('/admin/logout')
    def admin_logout():
        session.pop('admin_logged_in', None)
        return redirect(url_for('admin_login'))

    # ------------------------------------------------------------------
    # ADMIN STUDENTS PAGE
    # ------------------------------------------------------------------
    @app.route('/admin/students')
    def admin_students():
        if not session.get('admin_logged_in'):
            return redirect(url_for('admin_login'))
        students = Student.query.order_by(Student.student_id).all()
        return render_template('admin_students.html', students=students)

    # ------------------------------------------------------------------
    # ADMIN API: CRUD STUDENTS
    # ------------------------------------------------------------------
    @app.route('/api/admin/students', methods=['POST'])
    def admin_add_student():
        if not session.get('admin_logged_in'):
            return jsonify({"success": False, "message": "Unauthorized"}), 401
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "message": "Invalid JSON"}), 400
        student_id = data.get('student_id', '').strip()
        full_name = data.get('full_name', '').strip()
        dob_str = data.get('dob', '').strip()
        class_name = data.get('class_name', '').strip()
        if not all([student_id, full_name, dob_str, class_name]):
            return jsonify({"success": False, "message": "Thiếu thông tin sinh viên!"}), 400
        # Check duplicate
        if Student.query.filter_by(student_id=student_id).first():
            return jsonify({"success": False, "message": "Mã sinh viên đã tồn tại!"}), 400
        try:
            dob = date.fromisoformat(dob_str)
        except ValueError:
            return jsonify({"success": False, "message": "Ngày sinh không hợp lệ (YYYY-MM-DD)!"}), 400
        student = Student(
            student_id=student_id,
            full_name=full_name,
            dob=dob,
            class_name=class_name,
        )
        db.session.add(student)
        db.session.commit()
        return jsonify({"success": True, "message": "Thêm sinh viên thành công!", "student": student.to_dict()})

    @app.route('/api/admin/students/<student_id>', methods=['DELETE'])
    def admin_delete_student(student_id):
        if not session.get('admin_logged_in'):
            return jsonify({"success": False, "message": "Unauthorized"}), 401
        student = Student.query.filter_by(student_id=student_id).first()
        if not student:
            return jsonify({"success": False, "message": "Không tìm thấy sinh viên!"}), 404
        # Delete related attendance records first to avoid FK errors
        AttendanceSummary.query.filter_by(student_id=student_id).delete()
        db.session.delete(student)
        db.session.commit()
        return jsonify({"success": True, "message": "Xóa sinh viên thành công!"})

    @app.route('/api/admin/students/search')
    def admin_search_students():
        if not session.get('admin_logged_in'):
            return jsonify({"success": False, "message": "Unauthorized"}), 401
        q = request.args.get('q', '').strip()
        if not q:
            students = Student.query.order_by(Student.student_id).all()
        else:
            students = Student.query.filter(
                Student.student_id.ilike(f'%{q}%') | Student.full_name.ilike(f'%{q}%')
            ).order_by(Student.student_id).all()
        return jsonify([s.to_dict() for s in students])

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)
