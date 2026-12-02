import os
import random
from datetime import datetime, date, timedelta
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash

db = SQLAlchemy()

# ------------------------------------------------------------------
# ORM Models
# ------------------------------------------------------------------

class Student(db.Model):
    __tablename__ = 'students'

    student_id   = db.Column(db.String(20), primary_key=True)
    full_name    = db.Column(db.String(100), nullable=False)
    dob          = db.Column(db.Date, nullable=False)
    class_name   = db.Column(db.String(50), nullable=False)
    fingerprint_hash = db.Column(db.String(256), nullable=True)
    vein_hash        = db.Column(db.String(256), nullable=True)

    records = db.relationship('AttendanceSummary', backref='student', lazy=True)

    def to_dict(self):
        return {
            'student_id': self.student_id,
            'full_name': self.full_name,
            'dob': self.dob.isoformat(),
            'class_name': self.class_name,
            'fingerprint_hash': self.fingerprint_hash,
            'vein_hash': self.vein_hash,
        }


class AttendanceSummary(db.Model):
    __tablename__ = 'attendance_summary'

    id              = db.Column(db.Integer, primary_key=True, autoincrement=True)
    student_id      = db.Column(db.String(20), db.ForeignKey('students.student_id'), nullable=False)
    date            = db.Column(db.Date, nullable=False)
    check_in_time   = db.Column(db.DateTime, nullable=True)
    check_out_time  = db.Column(db.DateTime, nullable=True)
    status          = db.Column(db.String(20), nullable=False, default='absent')
    confidence_score = db.Column(db.Float, nullable=True)

    def to_dict(self):
        return {
            'id': self.id,
            'student_id': self.student_id,
            'date': self.date.isoformat(),
            'check_in_time': self.check_in_time.isoformat() if self.check_in_time else None,
            'check_out_time': self.check_out_time.isoformat() if self.check_out_time else None,
            'status': self.status,
            'confidence_score': self.confidence_score,
        }


# ------------------------------------------------------------------
# Initialisation & Seeding
# ------------------------------------------------------------------

# Virtual hashes – just SHA‑256 like strings for simulation
FINGERPRINT_FEATURES = [
    "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1",
    "b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2",
    "c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3",
    "d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4",
    "e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5",
]

VEIN_FEATURES = [
    "f0e1d2c3b4a5f6e7d8c9b0a1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0",
    "e1d2c3b4a5f6e7d8c9b0a1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0e1",
    "d2c3b4a5f6e7d8c9b0a1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0e1d2",
    "c3b4a5f6e7d8c9b0a1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0e1d2c3",
    "b4a5f6e7d8c9b0a1f2e3d4c5b6a7f8e9d0c1b2a3f4e5d6c7b8a9f0e1d2c3b4",
]

REGISTERED_STUDENTS = [
    {"student_id": "230001", "full_name": "Nguyễn Văn An",    "dob": "2003-05-12", "class_name": "CNTT01"},
    {"student_id": "230002", "full_name": "Trần Thị Bình",    "dob": "2003-08-21", "class_name": "CNTT01"},
    {"student_id": "230003", "full_name": "Lê Hoàng Cường",  "dob": "2002-11-03", "class_name": "CNTT02"},
    {"student_id": "230004", "full_name": "Phạm Minh Dung",   "dob": "2003-02-17", "class_name": "CNTT02"},
    {"student_id": "230005", "full_name": "Đỗ Thuỳ Dương",    "dob": "2003-09-30", "class_name": "CNTT01"},
]


def seed_database(app):
    """Create tables and insert mock data into app.db ."""
    with app.app_context():
        db.create_all()

        # Only seed if no students exist yet
        if Student.query.first():
            return

        # Insert 5 students
        for i, s in enumerate(REGISTERED_STUDENTS):
            student = Student(
                student_id      = s["student_id"],
                full_name       = s["full_name"],
                dob             = date.fromisoformat(s["dob"]),
                class_name      = s["class_name"],
                fingerprint_hash = FINGERPRINT_FEATURES[i],
                vein_hash       = VEIN_FEATURES[i],
            )
            db.session.add(student)

        db.session.commit()

        # Insert ~10 attendance records in the current week (Mon – Sun)
        today = date.today()
        # Find the most recent Monday
        monday = today - timedelta(days=today.weekday())

        statuses = ["present", "present", "present", "late", "present", "absent"]
        records_added = 0
        for day_offset in range(7):  # Mon … Sun
            d = monday + timedelta(days=day_offset)
            if d > today:
                break
            for student in Student.query.filter(Student.student_id.in_(["230001", "230002"])).all():
                if records_added >= 10:
                    break
                # Skip weekends for a bit more realism
                if d.weekday() >= 5 and random.random() < 0.7:
                    continue

                status = random.choice(statuses)
                base_hour = 7 if status != "late" else 8
                base_minute = random.randint(15, 45)
                check_in = datetime(d.year, d.month, d.day, base_hour, base_minute)
                check_out = datetime(d.year, d.month, d.day, base_hour + 8, random.randint(0, 59)) if status != "absent" else None

                if status == "absent":
                    conf = 0.0
                else:
                    conf = round(random.uniform(75.0, 98.0), 2)

                record = AttendanceSummary(
                    student_id=student.student_id,
                    date=d,
                    check_in_time=check_in,
                    check_out_time=check_out,
                    status=status,
                    confidence_score=conf,
                )
                db.session.add(record)
                records_added += 1

        db.session.commit()
        print(f"[DB] Seeded {Student.query.count()} students and {AttendanceSummary.query.count()} attendance records.")