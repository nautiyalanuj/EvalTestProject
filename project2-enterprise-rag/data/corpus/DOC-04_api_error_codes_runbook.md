doc_id: DOC-04
title: API & Cost Ingestion Error Codes Runbook
effective_date: 2026-04-10
status: active

## Standard Retry Policy
Clients calling the FinOps Cloud Ingestion API v2 should apply jittered exponential backoff on HTTP 429 and 5xx responses and never retry HTTP 400 validation errors without fixing the request payload.

## Error Code Reference Table
| Error Code | HTTP Status | Root Cause | Recommended Remediation |
| :--- | :--- | :--- | :--- |
| `ERR-4091` | 409 Conflict | Idempotency key collision on duplicate batch upload | Generate a fresh UUID v4 `X-Idempotency-Key` header and re-submit only if the original batch did not commit |
| `ERR-4017` | 401 Unauthorized | Rotated webhook HMAC signing secret mismatch | Fetch the dual-active secondary signing secret from Settings -> Webhooks and re-verify SHA-256 signature |
| `ERR-4298` | 429 Too Many Requests | Tenant burst quota exceeded (Enterprise cap: 1,200 req/min) | Respect the `Retry-After` header and batch cost events into 500-row payloads |
| `ERR-5032` | 503 Service Unavailable | EU ingestion shard write saturation during peak rollup | Wait at least 5 seconds with exponential backoff and monitor `status.finopscloud.example` |

## Webhook Replay Window
Failed webhook deliveries are automatically retried for up to **72 hours** before moving to the tenant dead-letter queue (DLQ).
