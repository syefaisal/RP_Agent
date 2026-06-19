Saved as `pipeline_structure.html` — open in any browser and it renders perfectly. To convert to PDF, just use **File → Print → Save as PDF** from the browser.

---

**On GitHub Actions** — the deployment plan in `DEPLOYMENT.md` already has three workflows defined. Here's how to wire them up:

**Step 1 — create the folder structure in your repo:**
```
.github/
  workflows/
    test.yml        ← runs on every PR
    staging.yml     ← auto-deploys on merge to main
    production.yml  ← manual approval required
```

**Step 2 — add your secrets in GitHub:**
Go to repo → Settings → Secrets and variables → Actions, then add:
- `ANTHROPIC_API_KEY`
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_ACCOUNT_ID`

**Step 3 — the three workflows do:**

| Workflow | Trigger | What it does |
|---|---|---|
| `test.yml` | Every PR | `pip install`, `python agent.py sample.jsonl`, `python evaluate.py` |
| `staging.yml` | Push to `main` | Builds Docker image, pushes to ECR, deploys to ECS Fargate staging |
| `production.yml` | Manual (`workflow_dispatch`) | Retags staging image as `:latest`, deploys to AWS Batch production |

