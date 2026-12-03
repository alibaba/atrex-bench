# Atrex-Bench Site

Static site for the Atrex-Bench project, built with [Astro](https://astro.build/) + [Tailwind CSS](https://tailwindcss.com/).

## Local Development

```bash
# 1. Extract operator data from the repo (generates src/data/operators.json)
python3 site/scripts/extract-data.py

# 2. Install dependencies
cd site
npm install

# 3. Start dev server
npm run dev
```

## Build

```bash
cd site
npm run build       # output → site/dist/
npm run preview     # preview the build locally
```

## Deploy

`site/dist/` is a self-contained static site — upload it to any static host
(GitHub Pages, Netlify, Vercel, Cloudflare Pages, S3 + CloudFront, …).

```bash
# From repo root
python3 site/scripts/extract-data.py
cd site && npm ci && npm run build
# then publish site/dist/ to your host
```

If deploying under a sub-path, set `base` in `astro.config.mjs` (e.g. `base: '/atrex-bench'`);
for a domain root use `base: '/'`.

> Automated GitHub Pages deployment is configured in
> `.github/workflows/deploy-pages.yml`, which runs `site/scripts/extract-data.py`,
> builds `site/dist/`, and publishes to GitHub Pages.

## Project Structure

```
site/
├── astro.config.mjs          # Astro config (base path, integrations)
├── package.json
├── tailwind.config.mjs
├── scripts/
│   └── extract-data.py       # Extracts operator data → src/data/operators.json
├── public/
│   └── favicon.svg
└── src/
    ├── layouts/Layout.astro   # Shared layout (nav, footer, i18n script)
    ├── components/            # Page sections (Hero, Overview, CollectionCatalog, etc.)
    ├── i18n/en.json           # UI text (client-side i18n scaffold)
    ├── pages/
    │   ├── index.astro        # Home (hero + overview)
    │   ├── data.astro         # Data (collections, operators, shapes, roofline)
    │   ├── collection/
    │   │   └── [id].astro     # Collection detail page (generated per collection)
    │   ├── operator/
    │   │   └── [id].astro     # Shared operator detail page (generated per operator)
    │   └── doc/
    │       ├── overview.astro  # Evaluation pipeline overview
    │       ├── quickstart.astro
    │       └── format.astro    # V2 data format spec
    └── styles/global.css      # Tailwind layers + design tokens
```

## Data Pipeline

`scripts/extract-data.py` (pure Python stdlib — no `pip install` needed in CI) reads from the repo's `data/` directory (auto-detecting V2 `operators/` + `collections/` or legacy V1 flat dirs) and `configs/hardware/` to generate `src/data/operators.json`. This file includes:

- V2 collection manifests (model, stage, hardware profile, parallelism, traffic, coverage, weighted operator list)
- Shared operators and per-collection appearances (`shape_range.json`, hidden `shape_cases.json`, `input.py`, sanitized `origin`, roofline bounds, and `T_Prod`)
- Hardware specs (`P_peak`, `B_peak`, optional `launch_overhead_us`)

Empty V2 datasets (`0 collections`) build cleanly with empty-state cards and links to the V2 Data Format docs and `v0.1.0` Legacy V1 Archive. To preview against the bundled V2 fixture:

```bash
DATA_DIR=tests/fixtures/v2_dataset python3 site/scripts/extract-data.py
cd site && npm run build
```

Run `python3 site/scripts/extract-data.py` whenever `data/` or `configs/hardware/` changes.

## Internationalization

The layout ships a small client-side i18n scaffold: `data-i18n` attributes are
swapped from `i18n/<lang>.json` on toggle. Only `en.json` is currently shipped.
To add a language, create `i18n/<lang>.json` and register it in `src/layouts/Layout.astro`.
