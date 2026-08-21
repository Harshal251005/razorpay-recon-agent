"""
Synthetic data generator for the reconciliation engine.

Produces four files in ./data/:
    orders.csv        - the merchant's own order ledger
    settlement.csv    - Razorpay-style settlement report
    bank_statement.csv- the merchant's bank account statement
    ground_truth.csv  - labelled answer key (which records are breaks, and why)

The generator deliberately injects a known set of reconciliation breaks so the
recon engine can be scored on precision and recall per break type.

Money model (matches how Razorpay actually settles):
    fee   = gross * MDR                    (2% here)
    tax   = fee * 0.18                     (GST on the fee)
    tds   = gross * 0.001                  (Sec 194-O, e-commerce operators)
    net   = gross - fee - tax - tds        (this is what hits the bank)

Settlements are BATCHED: many payments roll into one settlement_id, which maps
to one UTR, which maps to one credit line on the bank statement. That
many-to-one relationship is what makes reconciliation non-trivial.
"""

import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 2000
START_DATE = datetime(2026, 6, 1)
PERIOD_DAYS = 30
SETTLEMENT_LAG_DAYS = 2  # T+2

MDR = 0.02
GST_ON_FEE = 0.18
TDS_RATE = 0.001

# Record-level breaks (ledger vs settlement). Bank-layer breaks are injected
# separately below, because they affect a whole settlement batch, not one row.
BREAK_PLAN = {
    "TIMING_GAP": 60,          # captured in period, settles after period end
    "REFUND_NOT_SETTLED": 40,  # refunded, deduction lands in a later batch
    "PARTIAL_REFUND": 35,      # amounts legitimately differ
    "CHARGEBACK_DEDUCTION": 20,# dispute pulled out of the settlement
    "UNRECORDED_PAYMENT": 25,  # in settlement, absent from merchant ledger
    "DUPLICATE_LEDGER_ENTRY": 20,  # merchant booked the same order twice
    "ROUNDING_DIFF": 25,       # sub-rupee drift
}

# Batch-level breaks (settlement vs bank), counted in batches, not records.
N_BATCHES_MISSING_IN_BANK = 3   # credit never arrived
N_BATCHES_UTR_MANGLED = 5       # bank wrote the UTR in a different format

# Settlement rows that arrive with NO order_id at all. The order exists in the
# merchant ledger, but the only way to reunite them is amount + date matching.
N_ORPHANED_SETTLEMENTS = 80

# How real bank statements mangle a UTR. Some of these are recoverable by
# normalisation; some are genuinely lossy. Keeping the lossy ones in is the
# point - they are what stops the eval from being a rubber stamp.
UTR_CORRUPTIONS = [
    lambda u: f" {u.lower()}-cr ",        # case + padding + suffix
    lambda u: f"NEFT/{u}/RAZORPAY",       # wrapped in bank routing text
    lambda u: f"{u[:3]} {u[3:7]} {u[7:]}",# spaces inserted every few chars
    lambda u: u[-12:],                    # LOSSY: prefix truncated away
    lambda u: u.replace("UTR", "UTRN"),   # LOSSY: token no longer parses
]

random.seed(SEED)
np.random.seed(SEED)


def money(x):
    return round(float(x), 2)


def make_utr(i):
    return f"UTR{240600000000 + i}"


def compute_net(gross):
    fee = money(gross * MDR)
    tax = money(fee * GST_ON_FEE)
    tds = money(gross * TDS_RATE)
    return fee, tax, tds, money(gross - fee - tax - tds)


def build():
    orders, settlements, ground_truth = [], [], []

    # Assign each order a break type (most orders are clean).
    labels = ["CLEAN"] * N_ORDERS
    slots = random.sample(range(N_ORDERS), sum(BREAK_PLAN.values()))
    cursor = 0
    for break_type, count in BREAK_PLAN.items():
        for idx in slots[cursor:cursor + count]:
            labels[idx] = break_type
        cursor += count

    methods = ["card", "upi", "netbanking", "wallet"]
    method_weights = [0.30, 0.48, 0.15, 0.07]

    for i in range(N_ORDERS):
        label = labels[i]
        order_id = f"order_{i:06d}"
        payment_id = f"pay_{i:06d}"

        captured_at = START_DATE + timedelta(
            days=int(np.random.randint(0, PERIOD_DAYS)),
            hours=int(np.random.randint(0, 24)),
            minutes=int(np.random.randint(0, 60)),
        )
        gross = money(np.random.choice([199, 499, 999, 1499, 2999, 4999, 9999])
                      + np.random.randint(0, 100))
        method = str(np.random.choice(methods, p=method_weights))
        settled_at = captured_at + timedelta(days=SETTLEMENT_LAG_DAYS)

        order_status = "paid"
        settle_gross = gross
        emit_order = True
        emit_settlement = True
        note = ""

        # --- apply the injected break -----------------------------------
        if label == "TIMING_GAP":
            # Captured right at the end of the period; settles next month.
            captured_at = START_DATE + timedelta(days=PERIOD_DAYS - 1,
                                                 hours=int(np.random.randint(12, 24)))
            settled_at = captured_at + timedelta(days=SETTLEMENT_LAG_DAYS)
            emit_settlement = False  # falls outside the settlement file
            note = "captured in period, settles next cycle"

        elif label == "REFUND_NOT_SETTLED":
            order_status = "refunded"
            emit_settlement = False
            note = "refund raised, deduction lands in a later batch"

        elif label == "PARTIAL_REFUND":
            order_status = "partially_refunded"
            settle_gross = money(gross * np.random.uniform(0.4, 0.8))
            note = "partial refund, settled amount is legitimately lower"

        elif label == "CHARGEBACK_DEDUCTION":
            settle_gross = money(-gross)  # money clawed back
            note = "dispute deducted from settlement"

        elif label == "UNRECORDED_PAYMENT":
            emit_order = False
            note = "settled by Razorpay, missing from merchant ledger"

        elif label == "DUPLICATE_LEDGER_ENTRY":
            note = "merchant booked this order twice"

        elif label == "ROUNDING_DIFF":
            settle_gross = money(gross + np.random.choice([-0.03, -0.01, 0.02, 0.04]))
            note = "sub-rupee drift"

        if emit_order:
            orders.append({
                "order_id": order_id,
                "order_date": captured_at.strftime("%Y-%m-%d %H:%M:%S"),
                "customer_id": f"cust_{np.random.randint(1, 900):04d}",
                "gross_amount": gross,
                "currency": "INR",
                "status": order_status,
                "payment_method": method,
            })
            if label == "DUPLICATE_LEDGER_ENTRY":
                dup = dict(orders[-1])
                dup["order_id"] = order_id  # same id, booked twice
                orders.append(dup)

        if emit_settlement:
            fee, tax, tds, net = compute_net(abs(settle_gross))
            sign = -1 if settle_gross < 0 else 1
            settlements.append({
                "payment_id": payment_id,
                "order_id": order_id,
                "type": "dispute" if label == "CHARGEBACK_DEDUCTION" else "payment",
                "amount": money(sign * abs(settle_gross)),
                "fee": money(sign * fee),
                "tax": money(sign * tax),
                "tds": money(sign * tds),
                "net_amount": money(sign * net),
                "method": method,
                "captured_at": captured_at.strftime("%Y-%m-%d %H:%M:%S"),
                "settled_at": settled_at.strftime("%Y-%m-%d %H:%M:%S"),
                "_label": label,
            })

        ground_truth.append({
            "order_id": order_id,
            "payment_id": payment_id,
            "break_type": label,
            "note": note,
        })

    # --- batch settlements into settlement_ids / UTRs --------------------
    sdf = pd.DataFrame(settlements)
    sdf["settle_date"] = pd.to_datetime(sdf["settled_at"]).dt.date
    batch_ids, utrs = {}, {}
    for n, day in enumerate(sorted(sdf["settle_date"].unique())):
        batch_ids[day] = f"setl_{n:04d}"
        utrs[day] = make_utr(n)
    sdf["settlement_id"] = sdf["settle_date"].map(batch_ids)
    sdf["utr"] = sdf["settle_date"].map(utrs)

    # --- orphan some settlement rows -------------------------------------
    # Strip order_id from a sample of otherwise-clean rows. The order still
    # exists in the ledger; the matcher has to reunite them on amount + date.
    clean_pids = [
        f"pay_{i:06d}" for i in range(N_ORDERS) if labels[i] == "CLEAN"
    ]
    orphan_pids = set(random.sample(clean_pids,
                                    min(N_ORPHANED_SETTLEMENTS, len(clean_pids))))
    sdf.loc[sdf["payment_id"].isin(orphan_pids), "order_id"] = ""

    # --- bank statement: one credit line per settlement batch ------------
    # Bank-layer breaks are chosen per BATCH, because that is how they occur in
    # reality: a credit either lands or it doesn't, for the whole batch.
    all_batches = sorted(sdf["settlement_id"].unique())
    missing_batches = set(random.sample(all_batches, N_BATCHES_MISSING_IN_BANK))
    remaining = [b for b in all_batches if b not in missing_batches]
    mangled_batches = set(random.sample(remaining, N_BATCHES_UTR_MANGLED))

    bank_status = {}
    for sid in all_batches:
        if sid in missing_batches:
            bank_status[sid] = "MISSING_IN_BANK"
        elif sid in mangled_batches:
            bank_status[sid] = "UTR_FORMAT_MISMATCH"
        else:
            bank_status[sid] = "BANK_OK"

    bank_rows = []
    balance = 500000.0
    corruption_for = {
        sid: UTR_CORRUPTIONS[n % len(UTR_CORRUPTIONS)]
        for n, sid in enumerate(sorted(mangled_batches))
    }
    for day in sorted(sdf["settle_date"].unique()):
        batch = sdf[sdf["settle_date"] == day]
        sid, utr = batch_ids[day], utrs[day]
        credit = money(batch["net_amount"].sum())
        if sid in missing_batches:
            continue  # bank credit never arrived
        shown_utr = corruption_for[sid](utr) if sid in mangled_batches else utr
        balance = money(balance + credit)
        bank_rows.append({
            "txn_date": str(day),
            "description": f"NEFT RAZORPAY SOFTWARE PVT LTD {shown_utr}",
            "utr": shown_utr,
            "credit_amount": credit if credit > 0 else 0.0,
            "debit_amount": abs(credit) if credit < 0 else 0.0,
            "balance": balance,
            "ref_no": f"REF{random.randint(10**9, 10**10 - 1)}",
        })

    # --- second ground-truth layer: bank status per record ----------------
    pay_to_batch = dict(zip(sdf["payment_id"], sdf["settlement_id"]))
    gt = pd.DataFrame(ground_truth)
    gt["settlement_id"] = gt["payment_id"].map(pay_to_batch)
    gt["bank_break_type"] = gt["settlement_id"].map(bank_status).fillna("NOT_SETTLED")
    gt["requires_fuzzy"] = gt["payment_id"].isin(orphan_pids)

    sdf = sdf.drop(columns=["_label", "settle_date"])
    return pd.DataFrame(orders), sdf, pd.DataFrame(bank_rows), gt


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)  # created automatically, no setup needed
    orders, settlement, bank, truth = build()
    orders.to_csv("data/orders.csv", index=False)
    settlement.to_csv("data/settlement.csv", index=False)
    bank.to_csv("data/bank_statement.csv", index=False)
    truth.to_csv("data/ground_truth.csv", index=False)

    print(f"orders.csv         {len(orders):>6} rows")
    print(f"settlement.csv     {len(settlement):>6} rows")
    print(f"bank_statement.csv {len(bank):>6} rows")
    print(f"ground_truth.csv   {len(truth):>6} rows\n")
    print("Ledger-layer breaks (per record):")
    counts = truth[truth.break_type != "CLEAN"].break_type.value_counts()
    for k, v in counts.items():
        print(f"  {k:<24} {v}")
    print(f"  {'CLEAN':<24} {(truth.break_type == 'CLEAN').sum()}")
    print("\nBank-layer breaks (per record, driven by batch):")
    for k, v in truth.bank_break_type.value_counts().items():
        print(f"  {k:<24} {v}")
    print(f"\nOrphaned settlement rows (no order_id): {truth.requires_fuzzy.sum()}")
