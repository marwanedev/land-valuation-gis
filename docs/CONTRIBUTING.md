# Working on the repository (both members)

The course requires a commit history that shows the contribution of every member. Each member commits
the work they do **from their own GitHub account**.

## One-time setup
1. Accept the collaborator invitation (GitHub e-mail or https://github.com/notifications).
2. Make sure the e-mail address your git uses is verified on your GitHub account:
   `git config --global user.email` → must be listed at https://github.com/settings/emails
   (otherwise GitHub shows no avatar and the commits do not count for you).
3. Get the code and the tools:
   ```
   git clone https://github.com/marwanedev/land-valuation-gis.git
   cd land-valuation-gis
   pip install -r requirements-dev.txt
   ```

## Each time you work
```
git pull                      # get the latest version first
# ... edit files ...
git status                    # data/private/ and report/ must NOT appear
git add <the files you changed>
git commit -m "Short description of what you did"
git push
```

## Rules
- Never commit `data/private/` (listing URLs, İlan No) or `report/` (submitted privately). Both are in `.gitignore`.
- To work with the listings, put the collection workbook at `data/private/listings_raw.xlsx` and run
  `python -m src.pipeline all` (about 2 minutes).
- Check before pushing: `python -m pytest -q tests` and `streamlit run app/streamlit_app.py`.
