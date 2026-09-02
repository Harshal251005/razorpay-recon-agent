"""
Web interface for the reconciliation engine.

Run with:  streamlit run app.py

The matching logic lives in recon.py and is imported unchanged - this file is
presentation only. Keeping them separate means the engine can be tested and
scored without a browser, and the UI can't quietly change how money is matched.
"""

import io
import os

import pandas as pd
import streamlit as st

from recon import (
    classify,
    fuzzy_reunite,
    match_ledger_to_settlement,
    match_settlement_to_bank,
    score,
)
from llm_explain import active_provider, explain_row, get_explanations

st.set_page_config(page_title="Reconciliation Agent", layout="wide")


# ----------------------------------------------------------------------
# Pipeline - same order as recon.py main()
# ----------------------------------------------------------------------
def run_pipeline(orders, settlement, bank):
    settlement, fuzzy_stats = fuzzy_reunite(orders, settlement)

    ledger = match_ledger_to_settlement(orders, settlement)
    ledger["break_type"] = ledger.apply(classify, axis=1)

    bank_recon = match_settlement_to_bank(settlement, bank)

    pay_to_batch = dict(zip(settlement["payment_id"], settlement["settlement_id"]))
    batch_to_status = dict(zip(bank_recon["settlement_id"], bank_recon["bank_status"]))
    ledger["settlement_id"] = ledger["payment_id"].map(pay_to_batch)
    ledger["bank_break_type"] = (
        ledger["settlement_id"].map(batch_to_status).fillna("NOT_SETTLED")
    )
    return ledger, bank_recon, fuzzy_stats


@st.cache_data(show_spinner="Generating explanations...")
def load_explanations():
    """Cached across reruns so the API is called at most once per session."""
    return get_explanations()


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("Reconciliation agent")
st.caption(
    "Three-way match across merchant ledger, payment gateway settlement, and "
    "bank statement. Matching is deterministic; no model decides where money went."
)

with st.sidebar:
    st.header("Input")
    mode = st.radio("Data source", ["Upload files", "Use sample data"])

    st.divider()
    provider = active_provider()
    if provider:
        st.caption(f"Explanations: AI-generated via {provider[3]}")
    else:
        st.caption("Explanations: built-in fallback. Set GROQ_API_KEY "
                   "(free, no card) for AI-generated text.")
    orders = settlement = bank = truth = None

    if mode == "Upload files":
        f_orders = st.file_uploader("Order ledger", type="csv")
        f_settle = st.file_uploader("Settlement report", type="csv")
        f_bank = st.file_uploader("Bank statement", type="csv")
        f_truth = st.file_uploader("Ground truth (optional)", type="csv")

        if f_orders and f_settle and f_bank:
            orders = pd.read_csv(f_orders)
            settlement = pd.read_csv(f_settle)
            bank = pd.read_csv(f_bank)
            if f_truth:
                truth = pd.read_csv(f_truth)
        else:
            st.info("Upload all three files to run.")
    else:
        try:
            orders = pd.read_csv("data/orders.csv")
            settlement = pd.read_csv("data/settlement.csv")
            bank = pd.read_csv("data/bank_statement.csv")
            truth = pd.read_csv("data/ground_truth.csv")
            st.success("Loaded sample data from data/")
        except FileNotFoundError:
            st.error("No sample data. Run: python generate_data.py")

if orders is None:
    st.stop()

ledger, bank_recon, fuzzy_stats = run_pipeline(orders, settlement, bank)

total = len(ledger)
clean = int((ledger.break_type == "CLEAN").sum())
breaks = total - clean

c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", f"{total:,}")
c2.metric("Reconciled", f"{clean:,}", f"{clean / total:.1%}")
c3.metric("Breaks", f"{breaks:,}")
c4.metric("Batches", f"{len(bank_recon):,}")

missing = bank_recon[bank_recon.bank_status == "MISSING_IN_BANK"]
if len(missing):
    st.error(
        f"{len(missing)} settlement batch(es) have no matching bank credit - "
        f"Rs {missing.expected_credit.sum():,.2f} unaccounted for."
    )

tab1, tab2, tab3 = st.tabs(["Breaks", "Bank layer", "Accuracy"])

with tab1:
    kinds = sorted(ledger[ledger.break_type != "CLEAN"].break_type.unique())
    chosen = st.multiselect("Filter", kinds, default=kinds)
    view = ledger[ledger.break_type.isin(chosen)].copy()
    explanations = load_explanations()
    view["severity"] = view["break_type"].map(
        lambda b: explanations.get(b, {}).get("severity", "medium"))
    view["explanation"] = view.apply(
        lambda r: explain_row(r, explanations), axis=1)

    cols = [c for c in ["order_id", "payment_id", "break_type", "gross_amount",
                        "amount", "severity", "explanation"] if c in view.columns]
    st.dataframe(view[cols], width="stretch", height=420)

    buf = io.StringIO()
    view[cols].to_csv(buf, index=False)
    st.download_button("Download break report", buf.getvalue(),
                       "break_report.csv", "text/csv")

with tab2:
    st.dataframe(bank_recon, width="stretch")
    orphans = sum(fuzzy_stats.values())
    if orphans:
        st.write(
            f"**Fuzzy matching** - {orphans} settlement rows arrived with no "
            f"order_id. Reunited {fuzzy_stats['fuzzy']}, refused "
            f"{fuzzy_stats['ambiguous']} as ambiguous, "
            f"{fuzzy_stats['unmatched']} had no candidate."
        )
        st.caption(
            "Ambiguous rows are deliberately not guessed. A wrong pairing "
            "hides a real break and produces books that look balanced but "
            "are not, so these escalate to a human instead."
        )

with tab3:
    if truth is None:
        st.info("Upload a ground truth file to see precision and recall.")
    else:
        for title, col in [("Ledger layer", "break_type"),
                           ("Bank layer", "bank_break_type")]:
            if col in truth.columns:
                table, acc = score(ledger, truth, col, col)
                st.subheader(f"{title} - {acc:.1%} accuracy")
                st.dataframe(table, width="stretch")
