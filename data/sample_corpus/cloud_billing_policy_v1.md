---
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
