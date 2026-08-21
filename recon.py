"""
Reconciliation engine.

Three-way match across the merchant ledger, the Razorpay settlement report and
the bank statement, followed by rule-based classification of every break.

Design principle: the matching and classification layers are fully
DETERMINISTIC. No LLM touches the money logic. The LLM layer (llm_explain.py,
built later) only turns a classified break into human-readable prose for the
ops dashboard. That split is what makes this safe to put near real finance
data, and it is worth saying out loud in the pitch.

Run:  python3 recon.py
"""

import re

import pandas as pd

TOLERANCE = 0.005  # rupees; below this is exact-match noise
DATA = "data"


# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------
def load():
    orders = pd.read_csv(f"{DATA}/orders.csv")
    settlement = pd.read_csv(f"{DATA}/settlement.csv")
    bank = pd.read_csv(f"{DATA}/bank_statement.csv")
    return orders, settlement, bank


def normalise_utr(value):
    """
    Reduce a UTR to its digits.

    A UTR is identified by its number, not by the letters around it. Banks wrap
    it in routing text, split it with spaces, lowercase it, drop the prefix, or
    mangle the prefix into something else. All of those describe the same
    transfer, so the only reliable comparison is digits against digits.

    Both sides must be reduced this way. Normalising only the bank side leaves
    you comparing '240600000014' to 'UTR240600000014', which never matches.
    """
    if pd.isna(value):
        return ""
    return re.sub(r"\D", "", str(value))


DATE_WINDOW_DAYS = 1  # how far apart order date and capture date may be


def fuzzy_reunite(orders, settlement):
    """
    Reunite settlement rows that arrived with no order_id.

    Strategy: for each orphan, find ledger orders that are (a) not already
    claimed by an exact match, (b) within TOLERANCE on amount, and (c) within
    DATE_WINDOW_DAYS on date.

      exactly one candidate  -> reunite, mark match_method = "fuzzy"
      several candidates     -> REFUSE, mark "ambiguous"
      no candidates          -> leave unmatched

    Refusing on ambiguity is deliberate. A wrong pairing in reconciliation is
    worse than no pairing: it silently hides a real break and produces books
    that look balanced but aren't. The system should escalate, not guess.
    """
    settlement = settlement.copy()
    settlement["order_id"] = settlement["order_id"].fillna("").astype(str)
    settlement["match_method"] = "exact"

    orphan_mask = settlement["order_id"].str.strip() == ""
    if not orphan_mask.any():
        return settlement, {"fuzzy": 0, "ambiguous": 0, "unmatched": 0}

    claimed = set(settlement.loc[~orphan_mask, "order_id"])
    pool = orders[~orders["order_id"].isin(claimed)].copy()
    pool["order_date"] = pd.to_datetime(pool["order_date"])

    stats = {"fuzzy": 0, "ambiguous": 0, "unmatched": 0}
    used = set()

    for idx in settlement.index[orphan_mask]:
        amount = float(settlement.at[idx, "amount"])
        captured = pd.to_datetime(settlement.at[idx, "captured_at"])

        candidates = pool[
            (~pool["order_id"].isin(used))
            & ((pool["gross_amount"] - amount).abs() <= TOLERANCE)
            & ((pool["order_date"] - captured).abs()
               <= pd.Timedelta(days=DATE_WINDOW_DAYS))
        ]

        if len(candidates) == 1:
            oid = candidates.iloc[0]["order_id"]
            settlement.at[idx, "order_id"] = oid
            settlement.at[idx, "match_method"] = "fuzzy"
            used.add(oid)
            stats["fuzzy"] += 1
        elif len(candidates) > 1:
            settlement.at[idx, "match_method"] = "ambiguous"
            stats["ambiguous"] += 1
        else:
            settlement.at[idx, "match_method"] = "unmatched"
            stats["unmatched"] += 1

    return settlement, stats


# ----------------------------------------------------------------------
# Layer 1 — ledger vs settlement, exact match on order_id
# ----------------------------------------------------------------------
def match_ledger_to_settlement(orders, settlement):
    dupes = orders[orders.duplicated("order_id", keep=False)]["order_id"].unique()

    merged = orders.drop_duplicates("order_id").merge(
        settlement, on="order_id", how="outer", indicator=True
    )
    merged["is_duplicate_in_ledger"] = merged["order_id"].isin(dupes)
    return merged


# ----------------------------------------------------------------------
# Layer 2 — settlement batches vs bank credits, match on UTR
# ----------------------------------------------------------------------
def match_settlement_to_bank(settlement, bank):
    """
    Match settlement batches to bank credits, in three tiers:

      1. the raw UTR string matches exactly            -> BANK_OK
      2. it only matches after normalisation           -> UTR_FORMAT_MISMATCH
      3. it doesn't match at all                       -> MISSING_IN_BANK

    Tier 2 is the interesting one: the money DID arrive, so this is a data
    quality problem, not a missing payment. Reporting it as missing would send
    someone chasing a bank that already paid.
    """
    batches = (
        settlement.groupby(["settlement_id", "utr"], as_index=False)["net_amount"]
        .sum()
        .rename(columns={"net_amount": "expected_credit"})
    )
    bank = bank.copy()
    bank["utr_raw"] = bank["utr"].astype(str)
    bank["utr_clean"] = bank["utr"].map(normalise_utr)
    bank["bank_amount"] = bank["credit_amount"] - bank["debit_amount"]

    exact_lookup = dict(zip(bank["utr_raw"], bank["bank_amount"]))
    clean_lookup = dict(zip(bank["utr_clean"], bank["bank_amount"]))

    statuses, amounts = [], []
    for utr in batches["utr"]:
        if utr in exact_lookup:
            statuses.append("BANK_OK")
            amounts.append(exact_lookup[utr])
        elif normalise_utr(utr) in clean_lookup:
            statuses.append("UTR_FORMAT_MISMATCH")
            amounts.append(clean_lookup[normalise_utr(utr)])
        else:
            statuses.append("MISSING_IN_BANK")
            amounts.append(float("nan"))

    batches["bank_status"] = statuses
    batches["bank_amount"] = amounts
    batches["delta"] = (batches["expected_credit"] - batches["bank_amount"]).round(2)
    batches["bank_matched"] = batches["bank_status"] != "MISSING_IN_BANK"
    return batches


# ----------------------------------------------------------------------
# Layer 3 — classify every break
# ----------------------------------------------------------------------
def classify(row):
    side = row["_merge"]

    if side == "left_only":
        # In the merchant ledger, absent from the settlement report.
        if str(row.get("status")) in ("refunded", "partially_refunded"):
            return "REFUND_NOT_SETTLED"
        return "TIMING_GAP"

    if side == "right_only":
        # Razorpay settled it; the merchant never booked it.
        return "UNRECORDED_PAYMENT"

    if row.get("is_duplicate_in_ledger"):
        return "DUPLICATE_LEDGER_ENTRY"

    if str(row.get("type")) == "dispute" or row.get("amount", 0) < 0:
        return "CHARGEBACK_DEDUCTION"

    gap = round(float(row["gross_amount"]) - float(row["amount"]), 2)
    if abs(gap) <= TOLERANCE:
        return "CLEAN"
    if abs(gap) <= 1.0:
        return "ROUNDING_DIFF"
    if gap > 0:
        return "PARTIAL_REFUND"
    return "AMOUNT_MISMATCH"


# ----------------------------------------------------------------------
# Scoring — you injected the breaks, so you know the answers
# ----------------------------------------------------------------------
def score(predicted, truth, pred_col, truth_col):
    """Score one layer against its own ground-truth column."""
    df = predicted[["order_id", pred_col]].merge(
        truth[["order_id", truth_col]].rename(columns={truth_col: "actual"}),
        on="order_id", how="inner",
    ).rename(columns={pred_col: "pred"})
    rows = []
    for label in sorted(set(df["actual"]) | set(df["pred"])):
        tp = ((df.pred == label) & (df.actual == label)).sum()
        fp = ((df.pred == label) & (df.actual != label)).sum()
        fn = ((df.pred != label) & (df.actual == label)).sum()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({
            "break_type": label, "support": int(tp + fn),
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3),
        })
    return pd.DataFrame(rows), (df.pred == df.actual).mean()


def main():
    orders, settlement, bank = load()

    settlement, fuzzy_stats = fuzzy_reunite(orders, settlement)

    ledger = match_ledger_to_settlement(orders, settlement)
    ledger["break_type"] = ledger.apply(classify, axis=1)

    bank_recon = match_settlement_to_bank(settlement, bank)

    # Push the batch-level verdict down to every payment inside that batch.
    pay_to_batch = dict(zip(settlement["payment_id"], settlement["settlement_id"]))
    batch_to_status = dict(zip(bank_recon["settlement_id"], bank_recon["bank_status"]))
    ledger["settlement_id"] = ledger["payment_id"].map(pay_to_batch)
    ledger["bank_break_type"] = (
        ledger["settlement_id"].map(batch_to_status).fillna("NOT_SETTLED")
    )

    print("=" * 62)
    print("RECONCILIATION SUMMARY")
    print("=" * 62)
    total = len(ledger)
    clean = (ledger.break_type == "CLEAN").sum()
    print(f"Records examined      {total}")
    print(f"Reconciled clean      {clean}  ({clean / total:.1%})")
    print(f"Breaks flagged        {total - clean}\n")

    print("Ledger-layer breaks")
    for label, count in ledger[ledger.break_type != "CLEAN"].break_type.value_counts().items():
        print(f"  {label:<26} {count}")

    print("\nBank-layer status by batch")
    for label, count in bank_recon.bank_status.value_counts().items():
        print(f"  {label:<26} {count}")
    drift = bank_recon.loc[bank_recon.bank_matched, "delta"].abs().sum()
    print(f"  {'total drift on matched':<26} Rs {drift:,.2f}")

    orphans = sum(fuzzy_stats.values())
    if orphans:
        print(f"\nFuzzy matching ({orphans} settlement rows had no order_id)")
        print(f"  {'reunited':<26} {fuzzy_stats['fuzzy']}")
        print(f"  {'refused - ambiguous':<26} {fuzzy_stats['ambiguous']}")
        print(f"  {'no candidate found':<26} {fuzzy_stats['unmatched']}")

    try:
        truth = pd.read_csv(f"{DATA}/ground_truth.csv")
    except FileNotFoundError:
        return

    for title, pred_col, truth_col in [
        ("LEDGER LAYER  (orders vs settlement)", "break_type", "break_type"),
        ("BANK LAYER    (settlement vs bank)", "bank_break_type", "bank_break_type"),
    ]:
        table, accuracy = score(ledger, truth, pred_col, truth_col)
        print("\n" + "=" * 62)
        print(f"{title}   accuracy {accuracy:.1%}")
        print("=" * 62)
        print(table.to_string(index=False))

    ledger.to_csv(f"{DATA}/recon_output.csv", index=False)
    print(f"\nWrote {DATA}/recon_output.csv")


if __name__ == "__main__":
    main()
