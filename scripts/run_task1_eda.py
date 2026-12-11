import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, REPORTS_DIR
from src.data_loader import DataValidationError, load_ames_data
from src.eda_profiler import generate_full_eda_report


def configure_pandas_display() -> None:
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 60)


def main() -> int:
    configure_pandas_display()

    try:
        train_df, test_df, validation_summary = load_ames_data(DATA_DIR)
    except (FileNotFoundError, IsADirectoryError, DataValidationError) as exc:
        print(f"[LỖI DỮ LIỆU] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[LỖI KHÔNG MONG ĐỢI] {exc}", file=sys.stderr)
        return 1

    report_text = generate_full_eda_report(train_df, test_df, validation_summary)
    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "task1_eda_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nĐã lưu báo cáo EDA tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
