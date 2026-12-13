"""Generate the synthetic 'Nimbus Cloud Platform' enterprise knowledge base in four formats.

Intentional test conditions
* cloud_billing_policy_v1.md  vs  release_notes_2026_v2.html -> version conflict on API rate limits and overage billing
* troubleshooting_faq.txt -> request-timeout guidance differs for Staging vs Production (ambiguity test)
* account_access_manual.pdf -> multi-page PDF with headings (SSO, MFA reset, roles, lockout)
* product_configuration_guide.md -> distractor content (configuration topics, workspace limits)

Usage:  python scripts/generate_sample_data.py [--out data/sample_corpus]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BILLING_MD = """---
title: Nimbus Cloud Billing Policy
version: 1.0
effective_date: 2025-03-01
owner: Finance Operations
---

# Nimbus Cloud Billing Policy

This policy describes how Nimbus Cloud Platform subscriptions are billed, how usage limits are enforced and how
overage is charged. It applies to all customer organizations unless a signed order form states otherwise.

## 1. Billing Cycle

All subscriptions are billed monthly in advance. Invoices are issued on the 1st calendar day of each month and are
payable within 30 days (net 30). Annual prepaid contracts receive a single invoice at the start of the contract term.

## 2. Plan Tiers

| Plan | Monthly price | Included API requests per month | Support |
|------|---------------|---------------------------------|---------|
| Free | $0 | 50,000 | Community forum |
| Standard | $49 per seat | 2,000,000 | Email, next business day |
| Enterprise | Custom contract | 20,000,000 | 24x7 phone and dedicated CSM |

Seats are counted as the number of active members at the invoice date.

## 3. API Rate Limits

All plans are limited to **1,000 API requests per minute** per organization. Requests above the rate limit are
rejected with HTTP status 429 and error code ERR-429-RATE. Rate limits are enforced per organization, not per user
or per API key.

Burst traffic is not carried over: unused capacity in one minute does not increase the limit in the next minute.

## 4. Overage Billing

Usage above the monthly included API request quota is billed as overage at **$0.002 per API request**. Overage
charges are calculated at the end of the billing cycle and invoiced together with the next monthly invoice.
Overage cannot be pre-purchased on the Free plan; Free organizations are throttled once the quota is reached.

## 5. Refunds and Credits

Customers may request a refund within 14 days of a charge by opening a billing ticket. Refunds are issued to the
original payment method. When a plan is downgraded mid-cycle, the unused portion is applied as a prorated account
credit rather than a cash refund.

## 6. Payment Methods

Standard plans can be paid by credit card. Enterprise customers may also pay by ACH bank transfer or wire transfer
against an invoice. Payment by cheque is not accepted.

## 7. Late Payment and Suspension

If an invoice remains unpaid 15 days after its due date, the organization is placed in read-only mode. Accounts
unpaid 45 days after the due date are suspended, and data is retained for a further 30 days before deletion.
"""

RELEASE_NOTES_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="version" content="2.0">
  <meta name="date" content="2026-01-15">
  <title>Nimbus Platform 2.0 Release Notes</title>
  <style>body { font-family: sans-serif; } .cookie-banner { position: fixed; }</style>
  <script>window.analytics = {track: function () {}}; console.log("tracking loaded");</script>
</head>
<body>
  <div class="cookie-banner">We use cookies to improve your experience. <button>Accept all</button></div>
  <header><nav><a href="/">Home</a> | <a href="/docs">Docs</a> | <a href="/pricing">Pricing</a> | <a href="/login">Sign in</a></nav></header>
  <div class="breadcrumb">Docs / Release Notes / 2.0</div>
  <main>
    <h1>Release Notes: Nimbus Platform 2.0 (January 2026)</h1>
    <p>Release 2.0 was published on January 15, 2026. It introduces higher API throughput, a new overage billing
    model, audit log export and SCIM provisioning. Changes take effect on the dates stated in each section.</p>

    <h2>API Rate Limit Changes</h2>
    <p>Effective 2026-02-01, the API rate limit is increased to <strong>2,500 API requests per minute</strong> per
    organization on all plans. Requests above the new limit continue to return HTTP 429 with error code
    ERR-429-RATE.</p>
    <p>Clients do not need to change their integration; the new limit is applied automatically.</p>

    <h2>Overage Billing Update</h2>
    <p>Starting with the February 2026 billing cycle, overage above the monthly included API request quota is billed
    at <strong>$0.0015 per API request</strong>. Overage charges are now invoiced weekly instead of at the end of
    the billing cycle, so that large usage spikes are visible sooner.</p>

    <h2>New Features</h2>
    <h3>Audit Log Export</h3>
    <p>Organization Owners and Admins can export audit logs as CSV or JSON from Admin Console &gt; Security &gt;
    Audit Logs. Exports cover up to 365 days of history.</p>
    <h3>SCIM 2.0 Provisioning</h3>
    <p>Enterprise plans can provision and deprovision users automatically through SCIM 2.0 from Okta or Microsoft
    Entra ID. SCIM requires SSO to be configured first.</p>

    <h2>Deprecations</h2>
    <ul>
      <li>Legacy v1 API keys are deprecated and will stop working on 2026-06-30. Rotate to scoped v2 tokens before
      that date.</li>
      <li>The /v1/reports endpoint is replaced by /v2/analytics.</li>
    </ul>

    <h2>Known Issues</h2>
    <table>
      <tr><th>Issue</th><th>Workaround</th></tr>
      <tr><td>Audit log export may time out for ranges longer than 180 days</td><td>Export in two smaller date ranges</td></tr>
      <tr><td>SCIM group renames are not propagated</td><td>Rename the group manually in Admin Console</td></tr>
    </table>
  </main>
  <aside class="sidebar"><h4>Related articles</h4><p>Read our latest blog post about cloud cost optimization!</p></aside>
  <footer><p>&copy; 2026 Nimbus Inc. All rights reserved. Privacy | Terms</p></footer>
</body>
</html>
"""

TROUBLESHOOTING_TXT = """Title: Nimbus Troubleshooting FAQ
Version: 3.2
Last Updated: 2026-01-20
Owner: Customer Support Engineering

ERROR CODES

ERR-403-AUTH
------------
ERR-403-AUTH means the request was authenticated but is not authorized. The API token lacks the required scope,
or the user's role does not permit the action. To resolve it, regenerate the API token with the correct scopes in
Admin Console > Developer > API Tokens, or ask an Organization Admin to grant a role with the needed permission.

ERR-429-RATE
------------
ERR-429-RATE means the organization exceeded its API rate limit. Retry after the number of seconds given in the
Retry-After response header and add exponential backoff to your client.

ERR-502-GW
----------
ERR-502-GW is returned when the upstream gateway does not respond. It is usually transient. Retry the request; if
the error persists for more than 10 minutes, check the status page and open a support ticket.

REQUEST TIMEOUT CONFIGURATION

Staging Environment
-------------------
In the Staging environment the default request timeout is 60 seconds and the maximum allowed value is 120 seconds.
To change it, set the environment variable STAGING_TIMEOUT_SECONDS on the service and redeploy. Changes apply on
the next deployment.

Production Environment
----------------------
In the Production environment the default request timeout is 30 seconds and the maximum allowed value is 90
seconds. To change it, edit the request_timeout key in the prod.yaml configuration file and submit a change
request; production timeout changes require approval from the platform on-call engineer.

SSO LOGIN ISSUES

SSO login loop
--------------
If users are redirected back to the login page repeatedly, clear browser cookies for the Nimbus domain and confirm
that the identity provider clock is not skewed by more than 5 minutes. A skewed clock invalidates the SAML assertion.

WEBHOOKS

Webhook delivery failures
-------------------------
Failed webhook deliveries are retried 5 times with exponential backoff over approximately 2 hours. After the final
retry the event is marked as failed and can be replayed from Admin Console > Developer > Webhooks.
"""

CONFIG_GUIDE_MD = """---
title: Nimbus Product Configuration Guide
version: 2.0
date: 2026-01-10
---

# Nimbus Product Configuration Guide

## Workspaces

A workspace groups projects, members and API tokens. Each organization can create up to 50 workspaces. Workspace
names must be unique within the organization and can be changed at any time by a workspace Admin.

## Data Residency

When creating an organization you choose a data residency region: US, EU or APAC. The region cannot be changed
after creation; to move regions, create a new organization and migrate data with the export tool.

## Notification Settings

Users can configure email and in-app notifications from Profile > Notifications. Organization Admins can enforce
mandatory security notifications that users cannot disable.

## API Tokens

API tokens are created per workspace from Admin Console > Developer > API Tokens. Scoped v2 tokens can be limited
to read, write or admin scopes and can be given an expiry date of up to 365 days.

## Custom Domains

Enterprise organizations can serve the customer portal from a custom domain. Add a CNAME record pointing to
portal.nimbus.example and verify ownership in Admin Console > Branding > Custom Domain. TLS certificates are issued
automatically within 24 hours.
"""

PDF_SECTIONS = [
    ("1. Single Sign-On (SSO)", [
        ("1.1 Supported Protocols",
         "Nimbus supports SAML 2.0 and OpenID Connect (OIDC) for single sign-on. Tested identity providers include "
         "Okta, Microsoft Entra ID (formerly Azure AD) and Google Workspace."),
        ("1.2 Configuring SSO",
         "Only the Organization Owner can configure SSO. Open Admin Console > Security > Single Sign-On, upload the "
         "identity provider metadata XML, and verify your email domain. After SSO is enforced, password login is "
         "disabled for all members except the Organization Owner, who keeps a break-glass password."),
    ]),
    ("2. Multi-Factor Authentication (MFA)", [
        ("2.1 Enrolling in MFA",
         "Members can enrol an authenticator app (TOTP) or a hardware security key (FIDO2/WebAuthn). On enrolment, "
         "the user receives 10 single-use recovery codes, which should be stored somewhere safe."),
        ("2.2 Resetting MFA for a User",
         "If a user loses access to their authenticator app or security key, for example because their phone was "
         "lost or replaced, they can sign in with one of their recovery codes. If no recovery code is available, "
         "the user must contact a Workspace Admin. The Admin opens Admin Console > Users, selects the user and "
         "clicks Reset MFA. The user must then enrol a new MFA method within 24 hours of the reset, otherwise the "
         "account is locked until an Admin performs another reset."),
        ("2.3 Enforcing MFA",
         "Organization Owners can require MFA for every member from Admin Console > Security > Authentication "
         "Policy. Members without MFA are prompted to enrol at their next sign-in."),
    ]),
    ("3. Roles and Permissions", [
        ("3.1 Built-in Roles",
         "Nimbus has five built-in roles. Owner: full control including SSO, billing and organization deletion. "
         "Admin: manages users, workspaces, API tokens and MFA resets, but cannot change SSO or delete the "
         "organization. Billing Manager: views invoices, updates payment methods and downloads usage reports. "
         "Member: creates and edits projects in workspaces they belong to. Viewer: read-only access to projects."),
        ("3.2 Changing a Role",
         "Owners and Admins can change a member's role from Admin Console > Users > Edit Role. Only an Owner can "
         "promote another member to Owner, and an organization must always have at least one Owner."),
    ]),
    ("4. Account Lockout and Password Policy", [
        ("4.1 Account Lockout",
         "After 5 consecutive failed sign-in attempts, the account is locked for 30 minutes. An Admin can unlock "
         "the account earlier from Admin Console > Users > Unlock."),
        ("4.2 Password Requirements",
         "Passwords must be at least 12 characters long and include at least three of the following: uppercase "
         "letters, lowercase letters, digits and symbols. Passwords cannot reuse any of the last 5 passwords."),
    ]),
]


def build_pdf(path: Path) -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=13, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica", fontSize=10.5, leading=14)
    title = ParagraphStyle("Title", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22)

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Nimbus Account Access Manual - Internal Use")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    story = [Paragraph("Nimbus Account Access Manual", title),
             Paragraph("Version 4.1 - Effective date: 2025-11-01", body), Spacer(1, 12),
             Paragraph("This manual explains how employees and customers access Nimbus Cloud Platform accounts, "
                       "including single sign-on, multi-factor authentication and role-based permissions.", body),
             Spacer(1, 12)]
    for i, (sec, subs) in enumerate(PDF_SECTIONS):
        if i in (1, 3):
            story.append(PageBreak())
        story.append(Paragraph(sec, h1))
        for sub, text in subs:
            story.append(Paragraph(sub, h2))
            story.append(Paragraph(text, body))
            story.append(Spacer(1, 6))
    doc = SimpleDocTemplate(str(path), pagesize=A4, title="Nimbus Account Access Manual",
                            topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data" / "sample_corpus"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cloud_billing_policy_v1.md").write_text(BILLING_MD, encoding="utf-8")
    (out / "release_notes_2026_v2.html").write_text(RELEASE_NOTES_HTML, encoding="utf-8")
    (out / "troubleshooting_faq.txt").write_text(TROUBLESHOOTING_TXT, encoding="utf-8")
    (out / "product_configuration_guide.md").write_text(CONFIG_GUIDE_MD, encoding="utf-8")
    build_pdf(out / "account_access_manual.pdf")
    for p in sorted(out.iterdir()):
        print(f"  wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
