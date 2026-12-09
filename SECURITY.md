# Security and operational limits

LossBench is a research instrument. The control half (policy engine, HTTP
service, ledger, adapters) is a reference implementation for experiments on
synthetic data. Do not put it in front of real payments or real customer
data. The limits below were observed by an independent audit of commit
`2d0ea52` and are still true unless marked fixed.

| Area | Limit | Status |
|---|---|---|
| HTTP service | No authentication. Any caller can post decisions and events. | open |
| HTTP service | The tenant id is read from the request body and trusted, so one caller can write ledger events for another tenant. | open |
| Ledger | The hash chain catches an edit to one stored event. It does not catch removal of the newest events (truncation) or a rewrite of the whole chain, because no head hash is anchored outside the store. | open |
| Redaction | `proposed_action` and `observed_outcome` are stored as received. | open |
| Policy engine | A severity that was supplied but not recognised (`"SEV1"`, `null`, a number) used to be read as LOW and routed without a human. It is now escalated; `"critical"` in any letter case is read as CRITICAL. `tests/test_engine_fail_closed.py`. | fixed |
| Policy engine | A request with no `severity` key at all is treated as LOW. Callers must send the severity. | open, by design |
| Policy engine | A request with no usable `calibrated_p` is escalated at HIGH and CRITICAL and proceeds as p = 0 at LOW and MEDIUM (`docs/DECISIONS.md` D001). A risk estimate sent under a wrong key is "no estimate". | open, by design |
| Spend | `--max-cost` is checked once per call; a run can overshoot by the bounds of one call's attempts. | open |

## Data

All benchmark tasks are synthetic and seeded. No personal data, bank data or
customer data is in the repository or is needed to run it. Benchmark rows are
not payment instructions, settlement instructions, credentials or
authorizations. LossBench does not move money and must not be connected to
payment rails as an autonomous execution loop; any production adaptation must
preserve human override and require a human operator to authorize every
payment, settlement or other movement of money.

The Hugging Face payload builder additionally writes and validates
`artifact_governance.json` and scans the complete staged redistribution for
secret-shaped and PII-shaped content before replacement or upload. That scan
is a conservative tripwire, not a proof that every possible form of personal
data is absent.

## Model weights used by experiments

`experiments/local_llm` runs third-party open weights that are not
redistributed here. Each has its own licence, recorded with its file hash in
`docs/DECISIONS.md` (D009).

## Reporting

Open a GitHub issue. There is no private disclosure channel because nothing
here is deployed.
