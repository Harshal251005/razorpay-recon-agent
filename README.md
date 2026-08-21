# Reconciliation Agent

Three-way reconciliation across a merchant's order ledger, a Razorpay-style
settlement report, and a bank statement — with automatic classification and
plain-English explanation of every break.

## The problem

A merchant's books never tie out to their bank account. MDR fees, GST on those
fees, TDS under Section 194-O, refunds landing in later batches, chargebacks,
and T+2 timing gaps all create differences. Finance teams chase these manually,
line by line, every month.

The hard part is that settlements are **batched**: many payments roll into one
`settlement_id`, which maps to one UTR, which appears as a single credit line on
the bank statement. You cannot match row to row.

## Design principle

Matching and classification are **fully deterministic**. No LLM touches money
logic. The LLM layer only converts an already-classified break into readable
prose and a suggested action for the ops dashboard.

This is the difference between a demo and something you would let near real
financial data — and it is worth stating explicitly in the pitch.

```
orders.csv ──┐
             ├─► Layer 1: exact match on order_id      ─┐
settlement ──┤                                          ├─► classify ─► LLM explain ─► report
             ├─► Layer 2: batch → UTR → bank credit    ─┘
bank_stmt ───┘
```

## Running it

```bash
python3 generate_data.py   # writes data/*.csv including a labelled answer key
python3 recon.py           # matches, classifies, and scores itself
```

## Current results

2,000 records, 200 injected breaks, **96.5% overall classification accuracy**.

| Break type | Support | Precision | Recall |
|---|---|---|---|
| CHARGEBACK_DEDUCTION | 20 | 1.00 | 1.00 |
| DUPLICATE_LEDGER_ENTRY | 20 | 1.00 | 1.00 |
| PARTIAL_REFUND | 35 | 1.00 | 1.00 |
| REFUND_NOT_SETTLED | 40 | 1.00 | 1.00 |
| TIMING_GAP | 60 | 1.00 | 1.00 |
| UNRECORDED_PAYMENT | 25 | 1.00 | 1.00 |
| CLEAN | 1730 | 0.96 | 1.00 |
| **MISSING_IN_BANK** | 15 | **0.00** | **0.00** |
| **ROUNDING_DIFF** | 25 | **0.00** | **0.00** |
| **UTR_FORMAT_MISMATCH** | 30 | **0.00** | **0.00** |

## Known gaps — the work queue

Three break types score zero. The causes are understood:

1. **ROUNDING_DIFF** — `TOLERANCE` in `recon.py` is `0.05`, but injected drift is
   ±0.01–0.04, so these get swallowed as CLEAN. Lower the tolerance and add a
   separate rounding band.
2. **MISSING_IN_BANK** and **UTR_FORMAT_MISMATCH** — both are *bank-layer*
   breaks, but `classify()` only sees the ledger↔settlement join. The Layer 2
   result needs to be joined back down to record level so a payment inside an
   unmatched batch inherits that label.

Then:

3. **Fuzzy matching** — amount + date window, for records where `order_id` is
   absent or malformed on one side.
4. **LLM explainer** (`llm_explain.py`) — one call per break, returning cause and
   recommended action. Cache by break type so 200 breaks cost ~10 calls.
5. **Streamlit UI** — upload three CSVs, view the report, download it.
6. **Scale test** — regenerate at 50,000 rows and record the runtime.

## Homework before the panel

Read Razorpay's settlement and payments documentation. Know what MDR is, why the
cycle is T+2, what TDS is deducted on, and why refunds settle separately. Using
the vocabulary correctly in the interview signals more than code polish does.
