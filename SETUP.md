# Setup

You need [Git](https://git-scm.com), the [GitHub CLI](https://cli.github.com), [Claude Code](https://code.claude.com/docs/en/overview) and a paid Claude plan.

Run these commands inside this folder.

1. Sign in to GitHub:

   ```
   gh auth login
   ```

2. Create the repository and upload the files:

   ```
   git init -b main
   git add .
   git commit -m "Set up 20-day data science roadmap"
   gh repo create data-science-20-days --public --source=. --push
   ```

   If GitHub refuses the workflow file, run `gh auth refresh -s workflow`, then `git push -u origin main`.

3. Create a Claude token, then save it as a secret. Paste the token only when the second command asks for it:

   ```
   claude setup-token
   gh secret set CLAUDE_CODE_OAUTH_TOKEN
   ```

4. Build Day 1 now:

   ```
   gh workflow run daily-project.yml
   ```

   Watch it in the repository's **Actions** tab. After that, one project is built each day at about 08:37 IST.

## Good to know

- **Missed or failed day:** two retries run later the same day. If they fail too, the same project is tried the next day. To catch up, run step 4 again.
- **Change a project:** edit its entry in `plan.json` before its day.
- **Pause:** `gh workflow disable daily-project.yml`. Resume with `enable` in place of `disable`.
- **After Day 20:** the workflow stops building. Disable it with the command above.
- **Protected main branch:** the workflow pushes to `main`, so a rule that requires pull requests will block it.
- **API key instead of a subscription:** save it as `ANTHROPIC_API_KEY` and change the marked line in `.github/workflows/daily-project.yml`.
