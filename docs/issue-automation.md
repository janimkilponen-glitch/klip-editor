# Automated issue resolution (Unraid dev VM)

New GitHub issues can be analyzed, implemented, tested, and turned into a PR by
OpenCode running on a dedicated Ubuntu 24.04 VM on the Unraid server (`tower`).
When the PR's required tests pass, GitHub auto-merges it and the issue closes
automatically.

## Flow

1. **Trigger** — `.github/workflows/issue-agent.yml` listens for `issues`
   `opened` and `labeled` events.
2. **Authorization** — the `authorize` job runs on a GitHub-hosted runner. It
   allows:
   - issues opened by the repository owner, a member, or a collaborator; and
   - issues labeled `ai:ready` by the owner or a collaborator with write access.
   All other events stop before touching the self-hosted runner.
3. **Agent run** — the `resolve` job runs on the `klip-dev` self-hosted runner
   (`[self-hosted, linux, klip-dev]`). It checks out `main`, creates
   `ai/issue-<number>`, and runs the `issue-resolver` OpenCode agent with the
   issue title/body as untrusted input.
4. **Tests** — the workflow commits any remaining changes, rejects changes to
   protected automation files, and runs the full offline pytest suite on the VM.
5. **PR, CI and auto-merge** — on success it pushes the branch, opens a PR whose
   body contains `Fixes #<number>`, starts `.github/workflows/ci.yml` on the PR
   branch (GitHub-hosted Ubuntu), and enables squash auto-merge. If GitHub holds
   the bot-triggered `pull_request` CI run in `action_required`, the workflow
   approves that run (and otherwise falls back to `workflow_dispatch`).
6. **Finalize** — the workflow waits for the required `tests` check to pass and
   auto-merge to complete. It then deletes the temporary `ai/issue-<number>`
   branch, closes the issue as completed, dispatches the container image publish
   workflow on `main`, removes the in-progress labels, and posts a final comment
   with the merge commit.
7. **Issue report** — the workflow comments on the issue at start and finish, and
   labels it `ai:working`, `ai:pr-open`, or `ai:blocked`. Temporary logs,
   comments and screenshots from earlier runs are cleared at preflight, then the
   current run's logs (and optional browser screenshots from
   `/tmp/klip-screenshots/`) are uploaded as a workflow artifact for 14 days.

Why are CI approval, issue closing and image publish explicit? Actions performed
with `GITHUB_TOKEN` do not trigger further workflows or closing-keyword
processing. GitHub holds the `pull_request` CI run for a bot-opened PR in
`action_required`; approving it lets CI run normally. After auto-merge, the
workflow closes the issue itself and dispatches `publish-image.yml` on `main`
(`workflow_dispatch` is exempt from event suppression). No personal access token
is required.

## Issue labels and retries

| Label | Meaning |
|---|---|
| `ai:ready` | Applied by a maintainer to allow the agent to run on an issue (needed for issues opened by external users, or to retry a blocked issue). The workflow removes it when a run starts. |
| `ai:working` | The resolver is currently running on the issue. |
| `ai:pr-open` | An automated PR is open and waiting for CI or auto-merge. |
| `ai:blocked` | The resolver could not produce a safe, passing change; a human needs to review the issue comment. |

To retry a blocked or failed issue, remove and re-add `ai:ready` (or open a new
issue). If an open PR already exists for `ai/issue-<number>`, a new trigger only
comments with the PR link and does not start another agent run.

## Repository automation files

- `AGENTS.md` — project rules for agents: i18n (English + Finnish), real-browser
  verification for UI changes, offline tests, no new app pip dependencies, secret
  and user-state safety, Linux/Unraid compatibility.
- `opencode.jsonc` — default model (`opencode/deepseek-v4.1-flash-free`, a free
  OpenCode Zen model that needs no API key).
- `.opencode/agents/issue-resolver.md` — the primary agent: model, step budget,
  permissions (no external directories, no secret reads, no edits to automation
  files, no push/PR/gh commands) and its system prompt.
- `.github/workflows/issue-agent.yml` — authorization, agent run, tests, PR,
  CI approval/dispatch, auto-merge, finalization and issue reporting.
- `.github/workflows/ci.yml` — GitHub-hosted test workflow (`tests` job), also
  required by branch protection on `main`.
- `.github/ISSUE_TEMPLATE/issue.yml` — structured issue form.

## Security model

- **Trusted triggers only.** The repository is public, so external issues do not
  start the self-hosted agent automatically. A maintainer must add `ai:ready`.
  Issue text is still treated as untrusted input by the agent prompt.
- **GitHub-hosted PR CI only.** Only `issue-agent.yml` runs on the self-hosted
  runner, and only after the authorization job allows it. `ci.yml` runs on
  `ubuntu-latest`; fork or pull-request code never executes on the Unraid VM.
- **Unprivileged agent.** The runner service runs as the passwordless-login,
  non-sudo `ghrunner` user. OpenCode runs as the same user without repository
  credentials in its step environment; checkout uses `persist-credentials: false`.
  The workflow's `GITHUB_TOKEN` is only exposed to separate preflight, push/PR,
  and reporting steps.
- **Protected automation paths.** If the agent changes `.github/**`,
  `.opencode/**`, `opencode.jsonc`, or `AGENTS.md`, the workflow refuses to open
  a PR and marks the issue `ai:blocked`. Workflow/agent changes require human
  commits.
- **Branch protection.** `main` requires a PR and the `tests` status check, so
  auto-merge cannot bypass CI. Direct pushes to `main` are disabled for admins.
- **No repository secrets needed.** The default free model requires no auth. If
  you later switch to a paid provider, authenticate OpenCode only on the VM in
  `/home/ghrunner` (or add a provider key as a secret and expose it only to the
  agent step in the workflow); never commit credentials.

Because the agent runs code on the VM under `ghrunner`, do not add `ai:ready` to
an issue from someone you do not trust unless you accept that prompt-injection
content may execute commands as `ghrunner` inside this isolated VM.

## Dev VM details

| Item | Value |
|---|---|
| VM / libvirt domain | `klip-dev` on Unraid `tower` (autostart enabled) |
| Resources | 3 vCPU, 6 GB RAM, 60 GB qcow2 (thin) on the SSD `domains` share |
| OS | Ubuntu 24.04.5 LTS, cloud-init seed at `/mnt/user/domains/klip-dev/seed.iso` |
| Network | bridged on `br0` (LAN DHCP) |
| Admin user | `klip` (sudo, SSH key auth only; cloud-init disables root/password login) |
| Runner user | `ghrunner` (no sudo; owns `/home/ghrunner`) |
| Runner | GitHub Actions runner 2.339.1, labels `self-hosted`, `linux`, `x64`, `klip-dev` |
| Runner service | `actions.runner.janimkilponen-glitch-klip-editor.klip-dev-vm.service` |
| Test venv | `/home/ghrunner/klip-venv` (requirements + pytest + Playwright/Chromium) |
| Tools on VM | git, gh, ffmpeg, Docker Engine + Compose, OpenCode v2.6.7, Xvfb |

Find the VM's LAN IP from Unraid:

```sh
virsh domifaddr klip-dev --source agent
```

Administrative access from the Windows PC uses the dedicated key
`~/.ssh/id_ed25519_klip_dev` (public key installed by cloud-init; private key is
not in the repository). The Unraid host uses a separate key,
`~/.ssh/id_ed25519_klip_unraid`.

Useful commands on the VM (`ssh -i ~/.ssh/id_ed25519_klip_dev klip@<vm-ip>`):

```bash
systemctl status actions.runner.janimkilponen-glitch-klip-editor.klip-dev-vm.service
sudo systemctl restart actions.runner.janimkilponen-glitch-klip-editor.klip-dev-vm.service
sudo -u ghrunner -H bash -lc 'cd ~/klip-editor && git pull && ~/klip-venv/bin/python -m pytest -q'
```

On Unraid, VM files live under `/mnt/user/domains/klip-dev/`
(`ubuntu-24.04.qcow2`, `seed.iso`, `klip-dev.xml`).

## Changing the AI provider or model

The default is the free OpenCode Zen model
`opencode/deepseek-v4.1-flash-free`, configured in both `opencode.jsonc` and
`.opencode/agents/issue-resolver.md`. To switch models:

1. Authenticate the provider on the VM as `ghrunner` (interactive TTY required):
   `sudo -u ghrunner -H opencode auth login`, then verify with
   `sudo -u ghrunner -H opencode auth list`.
2. Change `model` in `opencode.jsonc` and `.opencode/agents/issue-resolver.md`
   to `<provider>/<model>` (for example an OpenCode Go/Zen subscription or your
   existing Google Gemini API key provider).
3. Commit and push the change via a PR (branch protection on `main` is enabled).
4. Test with a new issue or re-add `ai:ready`.

If a provider requires an environment variable, add it as a GitHub Actions
secret and map it **only** into the `Run issue resolver agent` step env of
`.github/workflows/issue-agent.yml`; do not pass it to preflight, push, or test
steps.

## Verification checklist

- Test check: `python -m pytest -q` passes on the VM (176 passed, 1 skipped)
  and on GitHub-hosted CI.
- Create a small owner-authored issue; confirm `ai:working` label and start
  comment, agent branch/PR, GitHub-hosted `tests` check, auto-merge, automatic
  issue close, and a fresh `Publish container image` run on `main`.
- If a run fails, inspect the `issue-<number>-logs` workflow artifact and the
  issue's `ai:blocked` comment; fix and re-add `ai:ready`.
