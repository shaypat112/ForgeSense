# ForgeSense hosted preview

The static preview displays the evaluator's output for three generated
recordings. It publishes selected synthetic fixture results as HTML.
Use the [local app](../../notes/m8.md) for WAV uploads and live inspection.

## Build

From the repository root:

```sh
preview_dir=$(mktemp -d)
uv run --locked python apps/preview/build.py "$preview_dir"
```

Open `index.html` in that directory. The generator runs the existing
frozen-evaluation fixture test and displays each decision, distance score,
and reason. A build fails if the fixture test fails.

## Host

[Open the hosted ForgeSense preview](https://shaypat112.github.io/ForgeSense/).
GitHub Pages serves the root of the dedicated `gh-pages` branch. For an
update, copy the generated `index.html` into a clean checkout of that branch,
keep `.nojekyll`, and commit and push the updated HTML.
[GitHub Pages setup](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)
