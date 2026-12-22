doc_id: DOC-08
title: Business Continuity & Disaster Recovery Plan
effective_date: 2026-02-18
status: active

## Multi-Region Failover Topology
FinOps Cloud operates an active-passive multi-region architecture: North America primary `us-east-1` fails over to `us-west-2`, and Europe primary `eu-central-1` fails over to `eu-west-1` to preserve EU data residency boundaries.

## Recovery Objectives (RPO & RTO)
Database transactions replicate asynchronously via encrypted PostgreSQL WAL shipping, achieving a **Recovery Point Objective (RPO) of 15 minutes** and a **Recovery Time Objective (RTO) of 60 minutes** for full platform restoration.

## Failover Testing Cadence
Production-equivalent disaster recovery failover drills are executed **quarterly** (every 90 days), and anonymized drill summary reports are available to Enterprise customers under NDA.
