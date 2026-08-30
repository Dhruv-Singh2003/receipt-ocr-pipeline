"""
summary.py
----------
Aggregates the structured, confidence-scored receipt records produced
by pipeline.py into a simple expense summary:
  - total spend
  - number of transactions
  - spend per store
  - count of receipts that needed manual review (low-confidence total)
"""


def _to_float(value):
    if value is None:
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def generate_summary(receipts: list[dict]) -> dict:
    total_spend = 0.0
    per_store = {}
    needs_review = 0
    valid_transactions = 0

    for r in receipts:
        total_field = r["total_amount"]
        store_field = r["store_name"]
        amount = _to_float(total_field["value"])
        store = store_field["value"] or "Unknown Store"

        if total_field.get("low_confidence"):
            needs_review += 1

        if amount is not None:
            total_spend += amount
            per_store[store] = round(per_store.get(store, 0.0) + amount, 2)
            valid_transactions += 1

    return {
        "total_spend": round(total_spend, 2),
        "number_of_transactions": len(receipts),
        "transactions_with_valid_amount": valid_transactions,
        "transactions_needing_review": needs_review,
        "spend_per_store": per_store,
    }
