# Deploying the website to AWS

The site runs as one Docker container on an **Amazon Lightsail container service** (Micro: 1 GB of memory, $10 a month, with a built-in HTTPS address). **GitHub Actions** builds and deploys it: every push to `master` runs the tests and the type check, builds the image, pushes it to Lightsail, waits for the new version to pass its health check, and fails loudly if Lightsail rolls it back.

GitHub logs in to AWS with **OpenID Connect**: AWS trusts short-lived tokens that GitHub issues to this repository's `main` branch, so no AWS keys are stored anywhere. The role it gets can only push images to and deploy Lightsail container services.

```
git push ─▶ GitHub Actions: pytest + mypy ─▶ docker build ─▶ Lightsail (push image, deploy, health check) ─▶ https://ipl-agent.<id>.us-west-2.cs.amazonlightsail.com
```

## Costs and limits

| Item | Cost |
|---|---|
| Lightsail container service, Micro, 1 node | $10/month (new Lightsail accounts get the first 3 months free on this size) |
| Model calls | Capped by the app at `DAILY_BUDGET_USD` (default $0.25/day, so at most about $7.50/month) |
| GitHub Actions | Free for public repositories |

The app also limits each visitor to `RATE_LIMIT_PER_HOUR` questions (default 20). For extra safety, give the site its own Anthropic and OpenAI API keys with a monthly spend limit set in each provider's console.

## One-time setup

1. **AWS account.** Create one at aws.amazon.com, turn on MFA for the root user, and create a budget alert under Billing → Budgets (for example, email at $15).
2. **Container service.** Lightsail console → Containers → Create container service. Region Oregon (`us-west-2`), power **Micro**, scale **1**, name **ipl-agent**. Skip the deployment step; GitHub Actions does it.
3. **Deploy role.** CloudFormation console (same region) → Create stack → upload `deploy/github-oidc-role.yaml`. Keep the defaults, tick the box acknowledging IAM resources, and create. When it finishes, copy **RoleArn** from the Outputs tab.
4. **GitHub settings.** In the repository: Settings → Secrets and variables → Actions.
   - Variables: `AWS_ROLE_ARN` = the RoleArn from step 3.
   - Secrets: `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`.
5. **Deploy.** Push to `master`. The Actions tab shows each step, and the last step prints the site's address.

Until `AWS_ROLE_ARN` is set, the workflow only runs the tests, so pushing before the AWS setup is safe.

## Changing settings

The model, prompt version, limits and backend are environment variables set in the `Dockerfile` (`IPL_AGENT_MODEL`, `IPL_ANSWER_MODEL`, `IPL_PROMPT_VERSION`, `DAILY_BUDGET_USD`, `RATE_LIMIT_PER_HOUR` and others). Change them there and push.

## Turning it off

Lightsail console → Containers → ipl-agent. Disable takes the site offline; to stop paying, delete the service. Delete the CloudFormation stack to remove the deploy role.
