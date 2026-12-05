"""Generate hearth/storage/model_test_catalog_seed.sql from hearth.models.model_test_bank."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hearth.models import model_test_bank

SEED_PATH = ROOT / "hearth" / "storage" / "model_test_catalog_seed.sql"


def main() -> int:
    sql_text = model_test_bank.render_catalog_seed_sql()
    SEED_PATH.write_text(sql_text, encoding="utf-8")
    count = len(model_test_bank.build_full_catalog()["scenarios"])
    print(f"Wrote {SEED_PATH} ({count} built-in model test scenarios).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
