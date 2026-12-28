# Hosting MarketMind (no card needed)

Pieces: GitHub Actions does the heavy daily work and publishes a data bundle; Render serves the app and downloads
that bundle whenever it wakes up.

## 1. GitHub
1. Push the project. Keep `.env` out of git (it is already ignored).
2. Settings > Secrets and variables > Actions:
   - Secret `MM_LLM_API_KEY` = your Gemini key
   - Variable `MM_LLM_MODEL` = `gemini-3.1-flash-lite` (optional; this is the default)
3. Actions tab > **nightly** > Run workflow. The first run imports all news and takes longer. When it finishes, the
   repo has a Release called `data` holding `bundle-full.tar.gz` and `bundle-site.tar.gz`.
4. Create a fine-grained personal access token (Settings > Developer settings): only this repo, permission
   **Contents: read-only**. Render uses it to download the bundle.

## 2. Render
1. New + > Blueprint, pick the repo (it reads `render.yaml`). Or New + > Web Service > Docker.
2. Set the three secret values: `BUNDLE_REPO` (name/repo), `GITHUB_TOKEN` (the token from step 1.4), `MM_PASSWORD`.
3. Deploy. Open the onrender.com address. The first load after idle takes about a minute.

## 3. Using it
- `/` is open to everyone: today's picks and how each was decided.
- `/lab` and every button that starts a job ask for a password (any user name, your `MM_PASSWORD`).
- Data refreshes every night at 07:00 IST. Run the workflow by hand any time from the Actions tab.

## Any VM instead (Oracle, AWS)
`docker compose up -d --build` with a `.env` copied from `.env.example`; see `deploy/aws_setup.sh`.
