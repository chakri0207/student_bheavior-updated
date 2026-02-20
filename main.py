print('Hello, Lightning World!')
from pathlib import Path
import shutil

folder = Path("student_perf_ml")              # your folder
zip_name = "student_perf_ml_backup"           # output will be student_perf_ml_backup.zip

# Create ZIP
zip_path = shutil.make_archive(zip_name, "zip", root_dir=folder)

print("✅ Created:", zip_path)
