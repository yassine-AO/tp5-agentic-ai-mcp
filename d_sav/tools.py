"""D.3 Read-only warranty lookup tool (`consulter_garantie`) for `agent_garantie`."""

from __future__ import annotations

import calendar
import json
from datetime import date
from pathlib import Path

from langchain_core.tools import tool

from shared.config import DATA_DIR

DEFAULT_WARRANTY_PATH = DATA_DIR / "warranty_registry.json"


def _add_months(start: date, months: int) -> date:
    total_months = start.month - 1 + months
    year = start.year + total_months // 12
    month = total_months % 12 + 1
    day = min(start.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def lookup_warranty_status(
    serial_number: str,
    registry_path: Path | str = DEFAULT_WARRANTY_PATH,
    today: date | None = None,
) -> dict:
    """Read-only lookup computing warranty status from fixture dates."""
    path = Path(registry_path)
    with path.open("r", encoding="utf-8") as f:
        registry = json.load(f)

    devices = registry.get("devices", {})
    key = serial_number.strip().upper()
    if key not in devices:
        return {
            "found": False,
            "serial_number": key,
            "message": f"Numéro de série '{serial_number}' introuvable dans le registre de garantie.",
        }

    entry = devices[key]
    purchase_dt = date.fromisoformat(entry["purchase_date"])
    warranty_months = int(entry["warranty_months"])
    expiry_dt = _add_months(purchase_dt, warranty_months)
    ref_date = today or date.today()
    is_valid = ref_date <= expiry_dt
    status_label = "SOUS GARANTIE (valide)" if is_valid else "HORS GARANTIE (expirée)"

    return {
        "found": True,
        "serial_number": key,
        "model": entry["model"],
        "customer": entry["customer"],
        "plan": entry["plan"],
        "purchase_date": purchase_dt.isoformat(),
        "warranty_months": warranty_months,
        "expiry_date": expiry_dt.isoformat(),
        "reference_date": ref_date.isoformat(),
        "in_warranty": is_valid,
        "status": status_label,
        "message": (
            f"Appareil {key} ({entry['model']}, client : {entry['customer']}) — "
            f"Statut au {ref_date.isoformat()} : {status_label}. "
            f"Achat le {purchase_dt.isoformat()}, couverture {warranty_months} mois "
            f"(expiration le {expiry_dt.isoformat()}, formule : {entry['plan']})."
        ),
    }


@tool
def consulter_garantie(serial_number: str) -> str:
    """Consulte en lecture seule le registre de garantie pour un numéro de série (ex: PX200-0042)."""
    res = lookup_warranty_status(serial_number)
    return res["message"]
