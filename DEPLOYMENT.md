# Deployment Plan: Context-Aware Messaging Pipeline

**Version:** 1.0  
**Scope:** Local development → AWS Staging → AWS Production  
**Pipeline:** Daily batch processing of JSONL prospect/resident records via LLM-assisted message generation

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│  DEV (Local Mac)                                                    │
│  .venv + python pipeline.py sample.jsonl                           │
│  Manual runs, local JSONL files, stdout output                     │
└────────────────────┬────────────────────────────────────────────────┘
                     │ git push → GitHub Actions CI
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│  STAGING (AWS us-east-1, separate account)                         │
│  ECR image → ECS Fargate task → S3 (input/output)                 │
│  EventBridge triggers daily. Smaller concurrency. Haiku model.     │
│  Manual promotion gate before prod deploy.                         │
└────────────────────┬────────────────────────────────────────────────┘
                     │ Manual approval in GitHub Actions
                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PRODUCTION (AWS us-east-1, prod account)                          │
│  EventBridge → AWS Batch → ECS Fargate (4 vCPU / 8GB)            │
│  S3 (input) → pipeline.py → S3 (output) → CloudWatch + SNS alerts │
│  Secrets Manager for API key. VPC with no public IP.              │
└─────────────────────────────────────────────────────────────────────┘
```

### Data Flow (Production)

```
EventBridge Scheduler (daily cron)
        │
        ▼
AWS Batch Job Queue
        │
        ▼
ECS Fargate Task (Docker container)
        │
        ├── Pull input JSONL from S3  (s3://prod-messaging/input/records-YYYY-MM-DD.jsonl)
        │
        ├── Stage 1: preprocess_record() × N workers (CPU, multiprocessing)
        │
        ├── Stage 2: async LLM calls → Anthropic API (max_concurrent=30)
        │            ↑ ANTHROPIC_API_KEY from Secrets Manager
        │
        ├── Stage 3: fair_housing check, assemble output
        │
        ├── Write results to S3  (s3://prod-messaging/output/results-YYYY-MM-DD.jsonl)
        │
        └── Emit metrics to CloudWatch → SNS alert on failure
```

---

## 2. Environment Specifications

### 2.1 Development (Local Mac)

| Concern | Value |
|---|---|
| Runtime | Python 3.11 in `.venv` |
| Input | Local JSONL files |
| Output | Local JSONL files + stdout |
| Scheduling | Manual (`python pipeline.py ...`) |
| API key | `export ANTHROPIC_API_KEY=...` in shell |
| Model | `claude-opus-4-5` (agent) / `claude-haiku-4-5-20251001` (pipeline) |
| Concurrency | `--max-concurrent 10` (laptop-friendly) |

**Purpose:** Feature development, unit testing, prompt iteration.

---

### 2.2 Staging (AWS)

| Concern | Value |
|---|---|
| AWS Account | Separate staging account (never share with prod) |
| Region | `us-east-1` |
| Compute | ECS Fargate, 2 vCPU / 4 GB RAM |
| Input | `s3://staging-messaging/input/` |
| Output | `s3://staging-messaging/output/` |
| Scheduling | EventBridge, same cron as prod |
| API key | AWS Secrets Manager (`/staging/anthropic/api-key`) |
| Model | `claude-haiku-4-5-20251001` only (cost control) |
| Concurrency | `--max-concurrent 10` |
| Record volume | Test subset ≤ 1,000 records |

**Purpose:** Integration testing, infrastructure validation, pre-prod smoke tests.  
**Promotion gate:** Staging must pass evaluate.py with avg score ≥ 0.80 before prod deploy.

---

### 2.3 Production (AWS)

| Concern | Value |
|---|---|
| AWS Account | Dedicated prod account |
| Region | `us-east-1` (primary), `us-west-2` (failover consideration) |
| Compute | AWS Batch → ECS Fargate, 4 vCPU / 8 GB RAM |
| Input | `s3://prod-messaging/input/` |
| Output | `s3://prod-messaging/output/` |
| Archive | `s3://prod-messaging/archive/` (90-day retention) |
| Scheduling | EventBridge Scheduler, daily cron |
| API key | AWS Secrets Manager (`/prod/anthropic/api-key`) |
| Model | `claude-haiku-4-5-20251001` |
| Concurrency | `--max-concurrent 30` |
| Record volume | Up to 100,000 records/run |

---

## 3. Infrastructure Components

### 3.1 Containerization

**Dockerfile** (place in project root):

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir boto3

# Copy source
COPY agent.py pipeline.py evaluate.py run.py ./

# Default entrypoint — overridden by AWS Batch job definition
ENTRYPOINT ["python", "run.py"]
```

**`run.py`** — S3-aware entrypoint (wraps pipeline.py for cloud runs):

```python
#!/usr/bin/env python3
"""
Cloud entrypoint: downloads input from S3, runs pipeline, uploads results.
Environment variables:
  INPUT_S3_URI    s3://bucket/input/records-2025-12-09.jsonl
  OUTPUT_S3_URI   s3://bucket/output/results-2025-12-09.jsonl
  MAX_CONCURRENT  (optional, default 30)
  MODEL           (optional, default claude-haiku-4-5-20251001)
"""
import os
import sys
import json
import boto3
import asyncio
import tempfile
from datetime import date
from pipeline import _run_async
from agent import preprocess_record
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def resolve_uri(uri: str) -> str:
    """Replace {date} placeholder with today's date."""
    return uri.replace("{date}", date.today().isoformat())

def s3_download(uri: str, local_path: str) -> None:
    bucket, key = uri.replace("s3://", "").split("/", 1)
    boto3.client("s3").download_file(bucket, key, local_path)
    print(f"[run] Downloaded {uri} → {local_path}", file=sys.stderr)

def s3_upload(local_path: str, uri: str) -> None:
    bucket, key = uri.replace("s3://", "").split("/", 1)
    boto3.client("s3").upload_file(local_path, bucket, key)
    print(f"[run] Uploaded {local_path} → {uri}", file=sys.stderr)

def main():
    input_uri  = resolve_uri(os.environ["INPUT_S3_URI"])
    output_uri = resolve_uri(os.environ["OUTPUT_S3_URI"])
    max_concurrent = int(os.environ.get("MAX_CONCURRENT", 30))
    model = os.environ.get("MODEL", "claude-haiku-4-5-20251001")

    with tempfile.TemporaryDirectory() as tmp:
        input_path  = f"{tmp}/input.jsonl"
        output_path = f"{tmp}/output.jsonl"

        # Download
        s3_download(input_uri, input_path)

        # Load
        with open(input_path) as f:
            records = [json.loads(l) for l in f if l.strip()]
        print(f"[run] {len(records)} records loaded", file=sys.stderr)

        # Pre-process
        with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as pool:
            preprocessed = list(pool.map(preprocess_record, records))

        # Generate
        results, _, cache_hits = asyncio.run(
            _run_async(preprocessed, max_concurrent, model)
        )

        # Write output
        with open(output_path, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

        # Upload
        s3_upload(output_path, output_uri)

    print(f"[run] Done. {len(results)} records processed, {cache_hits} cache hits.",
          file=sys.stderr)

if __name__ == "__main__":
    main()
```

---

### 3.2 S3 Bucket Structure

```
prod-messaging/
├── input/
│   └── records-YYYY-MM-DD.jsonl      ← dropped here by upstream system
├── output/
│   └── results-YYYY-MM-DD.jsonl      ← written by pipeline
└── archive/
    └── YYYY/MM/
        ├── records-YYYY-MM-DD.jsonl
        └── results-YYYY-MM-DD.jsonl
```

Lifecycle rule: move `archive/` to S3 Glacier after 90 days.

---

### 3.3 AWS Batch Job Definition (key fields)

```json
{
  "jobDefinitionName": "messaging-pipeline",
  "type": "container",
  "platformCapabilities": ["FARGATE"],
  "containerProperties": {
    "image": "123456789.dkr.ecr.us-east-1.amazonaws.com/messaging-pipeline:latest",
    "resourceRequirements": [
      {"type": "VCPU",   "value": "4"},
      {"type": "MEMORY", "value": "8192"}
    ],
    "environment": [
      {"name": "INPUT_S3_URI",
       "value": "s3://prod-messaging/input/records-{date}.jsonl"},
      {"name": "OUTPUT_S3_URI",
       "value": "s3://prod-messaging/output/results-{date}.jsonl"},
      {"name": "MAX_CONCURRENT", "value": "30"},
      {"name": "MODEL", "value": "claude-haiku-4-5-20251001"}
    ],
    "secrets": [
      {
        "name": "ANTHROPIC_API_KEY",
        "valueFrom": "arn:aws:secretsmanager:us-east-1:123456789:secret:/prod/anthropic/api-key"
      }
    ],
    "logConfiguration": {
      "logDriver": "awslogs",
      "options": {
        "awslogs-group": "/messaging-pipeline/prod",
        "awslogs-region": "us-east-1",
        "awslogs-stream-prefix": "batch"
      }
    },
    "executionRoleArn": "arn:aws:iam::123456789:role/messaging-pipeline-execution-role",
    "jobRoleArn":       "arn:aws:iam::123456789:role/messaging-pipeline-job-role"
  },
  "retryStrategy": {"attempts": 2},
  "timeout": {"attemptDurationSeconds": 7200}
}
```

---

### 3.4 EventBridge Scheduler

Triggers the Batch job daily at 2 AM UTC (records are ready overnight):

```json
{
  "ScheduleExpression": "cron(0 2 * * ? *)",
  "FlexibleTimeWindow": {"Mode": "FLEXIBLE", "MaximumWindowInMinutes": 30},
  "Target": {
    "Arn": "arn:aws:batch:us-east-1:123456789:job-queue/messaging-pipeline-queue",
    "RoleArn": "arn:aws:iam::123456789:role/eventbridge-batch-role",
    "BatchParameters": {
      "JobDefinition": "messaging-pipeline",
      "JobName": "messaging-pipeline-daily"
    }
  }
}
```

---

### 3.5 IAM Roles

**Job Role** (what the running container can do):
- `s3:GetObject` on `prod-messaging/input/*`
- `s3:PutObject` on `prod-messaging/output/*`
- `s3:PutObject` on `prod-messaging/archive/*`
- `secretsmanager:GetSecretValue` on `/prod/anthropic/api-key`
- `cloudwatch:PutMetricData`

**Execution Role** (what ECS uses to launch the container):
- `ecr:GetAuthorizationToken`, `ecr:BatchGetImage`
- `logs:CreateLogStream`, `logs:PutLogEvents`
- `secretsmanager:GetSecretValue` (to inject env vars at launch)

**No public IP.** Container runs in a private subnet with a NAT gateway for outbound Anthropic API calls.

---

### 3.6 Monitoring & Alerting

**CloudWatch Log Group:** `/messaging-pipeline/prod`

**CloudWatch Alarms:**

| Alarm | Condition | Action |
|---|---|---|
| JobFailed | Batch job status = FAILED | SNS → email + Slack |
| HighErrorRate | `_error` count > 1% of records | SNS → email |
| FairHousingViolation | `_fair_housing_violation` count > 0 | SNS → email + PagerDuty |
| LongRuntime | Job duration > 90 min | SNS → email |
| LowThroughput | Records processed < expected | SNS → email |

**CloudWatch Dashboard** (create once via AWS console or CDK):
- Records processed per run
- Cache hit rate
- LLM calls made
- Error count
- Fair housing flags
- Job duration

---

## 4. CI/CD Pipeline

**Tool:** GitHub Actions

```
.github/workflows/
├── test.yml         ← runs on every PR
├── staging.yml      ← runs on merge to main
└── production.yml   ← runs on manual approval
```

### `test.yml` — PR validation

```yaml
name: Test
on: [pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.11'}
      - run: pip install -r requirements.txt
      - name: Run deterministic tests
        run: python -c "
          import json
          from agent import preprocess_record, build_prompt
          records = [json.loads(l) for l in open('sample.jsonl') if l.strip()]
          records += [json.loads(l) for l in open('edge_cases.jsonl') if l.strip()]
          for r in records:
              p = preprocess_record(r)
              assert p['task_id'] == r['task_id']
          print(f'All {len(records)} records pass deterministic pre-processing')
        "
```

### `staging.yml` — deploy to staging on merge to main

```yaml
name: Deploy to Staging
on:
  push:
    branches: [main]
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment: staging
    steps:
      - uses: actions/checkout@v4
      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id:     ${{ secrets.STAGING_AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.STAGING_AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1
      - name: Build and push Docker image
        run: |
          aws ecr get-login-password | docker login --username AWS \
            --password-stdin 123456789.dkr.ecr.us-east-1.amazonaws.com
          docker build -t messaging-pipeline .
          docker tag messaging-pipeline:latest \
            123456789.dkr.ecr.us-east-1.amazonaws.com/messaging-pipeline:staging
          docker push \
            123456789.dkr.ecr.us-east-1.amazonaws.com/messaging-pipeline:staging
      - name: Trigger staging Batch job
        run: |
          aws batch submit-job \
            --job-name "staging-smoke-test-$(date +%Y%m%d)" \
            --job-queue messaging-pipeline-staging \
            --job-definition messaging-pipeline-staging
      - name: Wait and evaluate
        run: |
          # Wait for job, download output, run evaluate.py
          # Fail the pipeline if avg score < 0.80
          python scripts/wait_and_evaluate.py
```

### `production.yml` — manual promotion gate

```yaml
name: Deploy to Production
on:
  workflow_dispatch:       # manual trigger only
    inputs:
      confirm:
        description: 'Type DEPLOY to confirm production deployment'
        required: true
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment: production   # requires reviewer approval in GitHub
    if: ${{ github.event.inputs.confirm == 'DEPLOY' }}
    steps:
      - uses: actions/checkout@v4
      - name: Configure AWS credentials (prod)
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id:     ${{ secrets.PROD_AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.PROD_AWS_SECRET_ACCESS_KEY }}
          aws-region: us-east-1
      - name: Promote staging image to prod
        run: |
          # Retag the same image — no rebuild
          MANIFEST=$(aws ecr batch-get-image \
            --repository-name messaging-pipeline \
            --image-ids imageTag=staging \
            --query 'images[0].imageManifest' --output text)
          aws ecr put-image \
            --repository-name messaging-pipeline \
            --image-tag latest \
            --image-manifest "$MANIFEST"
      - name: Update Batch job definition
        run: |
          aws batch register-job-definition \
            --cli-input-json file://infra/batch-job-definition.json
```

**Promotion rule:** The same Docker image that passed staging is retagged `:latest` for production. No rebuild. This guarantees what was tested is what ships.

---

## 5. Deployment Process

### First-Time Setup (run once)

```bash
# 1. Create ECR repository
aws ecr create-repository --repository-name messaging-pipeline --region us-east-1

# 2. Create S3 buckets
aws s3 mb s3://prod-messaging --region us-east-1
aws s3 mb s3://staging-messaging --region us-east-1

# 3. Store API key in Secrets Manager
aws secretsmanager create-secret \
  --name /prod/anthropic/api-key \
  --secret-string "sk-ant-..."

# 4. Create IAM roles (use infra/iam.tf or aws console)
# 5. Create Batch compute environment, job queue
# 6. Create EventBridge schedule
# 7. Create CloudWatch log group and alarms
```

### Daily Promotion Flow

```
Developer pushes code
        │
        ▼
GitHub Actions: test.yml
  - Deterministic pre-processing tests
  - evaluate.py on sample.jsonl
        │ pass
        ▼
GitHub Actions: staging.yml (auto on merge to main)
  - Build Docker image
  - Push to ECR :staging
  - Trigger staging Batch job (1,000 records)
  - Run evaluate.py → avg score ≥ 0.80?
        │ pass
        ▼
Slack notification: "Staging passed. Ready for prod."
        │
        ▼ (manual: engineer clicks Deploy in GitHub)
GitHub Actions: production.yml
  - Requires reviewer approval (GitHub environment protection)
  - Retag :staging → :latest
  - Update Batch job definition
        │
        ▼
Next EventBridge trigger → runs new image automatically
```

---

## 6. Security

| Concern | Implementation |
|---|---|
| API key storage | AWS Secrets Manager, never in env vars or code |
| API key rotation | Secrets Manager rotation every 90 days |
| Network | Private subnet, NAT gateway for outbound, no inbound |
| IAM | Least privilege — job role has only the permissions listed in §3.5 |
| Container image | No root user, read-only filesystem where possible |
| S3 | Bucket policy blocks public access; server-side encryption (SSE-S3) |
| Audit trail | CloudTrail enabled on both accounts |
| Secrets in CI | GitHub Secrets, scoped to environment (staging vs prod) |
| Fair housing violations | Never delivered — flagged records held in S3 for human review |

---

## 7. Cost Estimate

### Infrastructure (monthly, production)

| Service | Usage | Est. Cost/Month |
|---|---|---|
| ECS Fargate | 4 vCPU × 1hr/day × 30 days | ~$5 |
| ECS Fargate memory | 8 GB × 1hr/day × 30 days | ~$1 |
| S3 storage | ~1 GB/day × 30 days | ~$1 |
| S3 requests | PUT/GET per run | < $1 |
| CloudWatch Logs | ~100 MB/run | ~$1 |
| CloudWatch Alarms | 5 alarms | ~$1 |
| Secrets Manager | 1 secret | < $1 |
| ECR storage | ~500 MB image | < $1 |
| **Infra total** | | **~$12/month** |

### Anthropic API (per run, 100k records)

| Scenario | LLM calls | Est. Cost/Run |
|---|---|---|
| No caching | 90,000 calls (10% no-send) | ~$27 |
| 40% cache hit | 54,000 calls | ~$16 |
| 60% cache hit | 36,000 calls | ~$11 |

*Based on Haiku pricing ~$0.0003/call (input + output tokens per message).*

**Total estimated monthly cost: $30–$55** (infra + API, 100k records/day)

---

## 8. Rollback Strategy

**Immediate rollback (< 5 minutes):**

```bash
# Retag the previous image as latest
aws ecr batch-get-image \
  --repository-name messaging-pipeline \
  --image-ids imageTag=previous \
  --query 'images[0].imageManifest' --output text | \
aws ecr put-image \
  --repository-name messaging-pipeline \
  --image-tag latest \
  --image-manifest -
```

**Procedure:**
1. Detect failure via CloudWatch alarm → SNS notification
2. Engineer retags previous ECR image as `:latest` (command above)
3. Re-submit Batch job manually if today's run failed
4. Open GitHub issue to track root cause
5. Fix → re-test on staging → re-promote

**Tagging convention:**

```
:latest     → current production image
:staging    → current staging candidate
:previous   → last known-good production image (always maintained)
:YYYY-MM-DD → date-stamped archive (kept 30 days)
```

---

## 9. Runbook

### Trigger a run manually

```bash
aws batch submit-job \
  --job-name "manual-run-$(date +%Y%m%d-%H%M)" \
  --job-queue messaging-pipeline-prod \
  --job-definition messaging-pipeline
```

### Check today's logs

```bash
aws logs tail /messaging-pipeline/prod --follow --since 1h
```

### Download and inspect today's output

```bash
aws s3 cp s3://prod-messaging/output/results-$(date +%Y-%m-%d).jsonl ./
python evaluate.py \
  <(aws s3 cp s3://prod-messaging/input/records-$(date +%Y-%m-%d).jsonl -) \
  results-$(date +%Y-%m-%d).jsonl
```

### Check for fair housing flags

```bash
grep '_fair_housing_violation' results-$(date +%Y-%m-%d).jsonl | wc -l
```

### Force a cache clear (next run re-generates all messages)

The cache is in-memory per run. No action needed — each Batch job starts fresh.

---

## 10. File Structure (final project)

```
messaging-pipeline/
├── agent.py                  # Deterministic tools + single-record runner
├── pipeline.py               # High-throughput async pipeline
├── evaluate.py               # Evaluator
├── run.py                    # Cloud entrypoint (S3 I/O wrapper)
├── requirements.txt
├── Dockerfile
├── README.md
├── DEPLOYMENT.md             # This document
├── sample.jsonl              # Original test cases
├── edge_cases.jsonl          # 11 edge case tests
├── .github/
│   └── workflows/
│       ├── test.yml
│       ├── staging.yml
│       └── production.yml
├── infra/
│   ├── batch-job-definition.json
│   ├── eventbridge-schedule.json
│   └── iam.tf                # Terraform for IAM roles (optional)
└── scripts/
    └── wait_and_evaluate.py  # CI helper: polls Batch, downloads output, scores
```
