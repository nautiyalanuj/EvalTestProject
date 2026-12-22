doc_id: DOC-03
title: Security, Encryption & Log Retention Policy
effective_date: 2026-02-01
status: active

## Encryption & Key Management
All customer billing metadata and telemetry are encrypted in transit using **TLS 1.3** and at rest using **AES-256-GCM**. Customer-managed encryption keys (CMEK) in AWS KMS or Azure Key Vault undergo automated cryptographic rotation every **90 days**.

## Audit Log Retention Schedule
| Subscription Tier | Audit Log Retention Period | Export Format | SIEM Streaming |
| :--- | :--- | :--- | :--- |
| Starter | 30 days | CSV | Not included |
| Growth | 90 days | CSV / JSON | Webhook only |
| Enterprise | 400 days | CSV / JSON / Parquet | Splunk, Datadog, Sentinel |

## GDPR Data Erasure & Privacy Requests
Formal GDPR Article 17 erasure requests are acknowledged within **72 hours** and fully purged from primary stores and backups within **14 calendar days**, after which a signed deletion attestation is issued by the Privacy Officer.
