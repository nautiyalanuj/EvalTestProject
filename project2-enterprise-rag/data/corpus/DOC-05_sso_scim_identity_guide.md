doc_id: DOC-05
title: Enterprise Identity, SAML SSO & SCIM Provisioning Guide
effective_date: 2026-03-05
status: active

## Domain Verification & SAML 2.0 Setup
Enabling SAML 2.0 Single Sign-On requires proving domain ownership by publishing a DNS TXT record under `_finops-verify.<yourdomain.com>`. Both Okta and Microsoft Entra ID are natively supported, and SAML signing certificates can be staged with a **7-day dual-certificate rollover window** to avoid login downtime.

## Automated Directory Sync (SCIM v2.0)
User lifecycle provisioning and deprovisioning via SCIM v2.0 runs on a **15-minute** polling cycle (instant push for Entra ID and Okta webhooks). When a user is deactivated in the IdP, active FinOps Cloud web sessions and personal API tokens are revoked automatically within **5 minutes**.

## MFA & Organization Owner Recovery
Hardware security keys (**FIDO2 / WebAuthn**) and TOTP authenticator apps are supported for MFA. If an Organization Owner departs without transferring ownership, account recovery requires written authorization from **two verified existing Admins** plus a live video identity verification call with Security Support.
