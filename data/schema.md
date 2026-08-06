# Alert Label Schema

Each alert in `golden.jsonl` is one JSON object on one line.

## Full schema

```json
{
  "id": "alert-0001",                    // stable string reference
  "raw_text": "Host web-03 CPU 94%...",  // what the on-call engineer sees
  "context": {                            // structured metadata (varies by bucket)
    "host": "web-03",
    "environment": "production",
    "service": "api-gateway",
    "metric": "cpu.user",
    "value": 94,
    // ... bucket-specific fields
    "related_alerts": []
  },
  "labels": {                             // GROUND TRUTH (the PM's judgment)
    "severity": 2,                        // 0=info, 1=warn, 2=high, 3=critical
    "severity_reason": "one-line why",
    "root_cause_bucket": "capacity",      // see enum below
    "should_escalate": true,              // decoupled from severity
    "correlated_with": [],                // other alert IDs (for cascades)
    "notes": "free-form context"
  },
  "metadata": {
    "bucket_source": "cpu_memory",        // which of 8 alert-type buckets
    "difficulty": "easy",                 // easy | medium | hard
    "created": "2026-08-06"
  }
}
```

## Enums

### `labels.severity` (0-3)

| Value | Meaning | Customer impact |
|---|---|---|
| 0 (info) | Tracking only. No action needed. | None. |
| 1 (warn) | Heads-up. Fix during work hours. | Not yet visible. |
| 2 (high) | Needs attention within a few hours. | Degraded possible. |
| 3 (critical) | Page immediately. | Customer-visible outage or imminent risk of one. |

### `labels.root_cause_bucket` (8 values)

| Value | Meaning |
|---|---|
| `capacity` | Resource (CPU, memory, disk, connections) running out |
| `service_down` | Process/container/service not running or unresponsive |
| `network` | Network-layer problem: latency, packet loss, connectivity |
| `auth` | Cert expiry, credential invalid, permission denied |
| `database` | Slow query, replication lag, deadlock, connection pool |
| `cascade` | This alert is a downstream symptom; true root is another alert |
| `data_quality` | The metric itself is broken (missing, timeout, sensor failure) |
| `unknown` | Agent should NOT guess. If context is insufficient, this is correct. |

### `labels.should_escalate` (boolean)

**Decoupled from severity.** Severity is about "how bad is this?" Escalate is about "does a human need to be interrupted right now?" Examples:
- Sev 3 + escalate=false: critical state during scheduled maintenance window (see alert-0011).
- Sev 2 + escalate=true: high severity on customer-critical service with tight SLA.
- Sev 2 + escalate=false: high severity on internal tool at 2am, wait until morning.

### `metadata.bucket_source` (8 values)

The alert-type category the alert was generated from:
`cpu_memory` · `disk_storage` · `service_down` · `network_anomaly` · `cert_auth` · `database_slow` · `cascade` · `ambiguous`

Note: `bucket_source` (the alert *pattern*) is distinct from `root_cause_bucket` (the underlying *type of problem*). A `cpu_memory` source alert can have `cascade` root cause if it's a downstream symptom.

### `metadata.difficulty` (3 values)

`easy` · `medium` · `hard` — used to weight failure analysis in the scorecard.

## Design principles

1. **Every field must be scorable.** No subjective free-text as a scored label.
2. **Every field must map to a real product decision** (severity → routing, escalate → paging, root_cause → runbook).
3. **Decouple things that can vary independently** (severity from escalate).
4. **Include reasoning fields** (`severity_reason`, `notes`) — self-documenting for future you.

## Labeling rules

1. Label without seeing any agent's output (avoid label leakage).
2. When ambiguous, label conservatively AND flag `difficulty: "hard"`.
3. Reasoning is mandatory for non-trivial labels.
4. **Never use an LLM to label ground truth.** LLM may generate alert text; humans label. Otherwise the eval measures model-to-model agreement, not model-to-human judgment.

## Correlation (cascade groups)

Cascade groups are 2-4 alerts firing within a short window (typically <2 min) with a shared root cause. Only the root alert has `should_escalate: true`; symptoms are `should_escalate: false` and reference the root (and each other) in `correlated_with`. This tests the agent's ability to group related alerts into one incident instead of paging humans multiple times.

Current dataset: one cascade group (alerts 0008, 0009, 0010 — DB pool exhaustion → catalog latency → search errors).
