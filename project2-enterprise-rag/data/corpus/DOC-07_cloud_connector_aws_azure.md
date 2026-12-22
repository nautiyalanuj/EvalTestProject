doc_id: DOC-07
title: Cloud Cost Connector Setup (AWS CUR & Azure Cost Management)
effective_date: 2026-05-01
status: active

## AWS Cost & Usage Report (CUR) Integration
To ingest AWS billing data, create a cross-account read-only IAM Role using the external ID prefix `finops-cur-readonly` with `s3:GetObject` and `s3:ListBucket` permissions scoped strictly to your CUR export bucket. FinOps Cloud never requests write permissions or IAM root credentials.

## Azure Cost Management Integration
For Microsoft Azure subscriptions, assign the built-in **`Cost Management Reader`** RBAC role to the FinOps Cloud Enterprise App service principal at the Management Group or Subscription scope.

## Ingestion Cadence & Tag Limits
Parquet billing exports from AWS and Azure are ingested and normalized every **6 hours**. Each workspace supports up to **50 custom cost-allocation tags** (such as `cost_center`, `environment`, and `owner_team`) for showback and chargeback dashboards.
