import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict

resume = (PROJECT_ROOT / "app" / "examples" / "analyst_in_progress_resume.txt").read_text(
    encoding="utf-8"
)

jd = (PROJECT_ROOT / "app" / "examples" / "analyst_intern_jd.txt").read_text(
    encoding="utf-8"
)

print(json.dumps(predict(resume, jd), indent=2))