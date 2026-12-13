# Landing page

Static one-pager for dronemap.ai (domain not yet registered).

Serves three jobs: say what the product is, name the customers it's for, and capture pilot leads.

## Deploy

**Netlify / Vercel:** drop the folder in, done.

**GitHub Pages:**
```bash
git subtree push --prefix web origin gh-pages
```

Then enable Pages in repo settings pointing at `gh-pages`.

**Cloudflare Pages:** connect the repo, set build output to `web/`.

## Edit

Just `index.html` for now. No build step. When content grows beyond one page, split into Astro.

## Form

The waitlist form is a no-op `alert` right now. Before going live, wire it to one of:
- Tally.so (no-code, free)
- Formspree (one POST endpoint)
- Our own FastAPI `/v1/waitlist` once we have one
