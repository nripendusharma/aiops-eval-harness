# data/

Home of the golden dataset that this whole harness scores against.

## Contents

- `golden.jsonl` — hand-labeled synthetic IT alerts, one JSON object per line.
- `schema.md` — the label schema and generation methodology (so anyone can reproduce or extend the dataset).

## Current state

**20 alerts labeled** (2026-08-06). Distribution:

| Dimension | Values |
|---|---|
| Severity | 2×sev0, 5×sev1, 5×sev2, 8×sev3 |
| Root cause | 4×capacity, 3×database, 2×cascade, 2×auth, 3×service_down, 3×unknown, 1×network, 2×data_quality |
| Escalate | 9×true, 11×false |
| Buckets covered | cpu_memory, disk_storage, cert_auth, service_down, network_anomaly, database_slow, cascade (3-alert group), ambiguous — **all 8 buckets** |
| Difficulty | 7 easy, 8 medium, 5 hard |

Includes both critical AIOps test cases:
- **Cascade group** (alert-0008/0009/0010): 3 alerts with 1 root cause; only root escalates.
- **Maintenance window edge case** (alert-0011): sev 3 state but escalate=false.
- **Context-aware severity trio** (alerts 4/11/20): same "service down" pattern, three different label combinations based on customer-facing and maintenance-window context.
- **Data quality distinction** (alerts 13/19): metric broken vs underlying system healthy.
- **Calibrated uncertainty** (alerts 6/16): "unknown" root_cause when evidence is insufficient.

Next step: expand to 100 alerts via same interactive process, OR run agent v1 against these 20 first to shake out the eval loop.

## Labeling authority

All labels are hand-decided by Nripendu Sharma, with pushback from Claude on ambiguous cases (interviewer-style challenge). No LLM was used to label ground truth. Alert text is synthetic; labels are human.
