---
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
