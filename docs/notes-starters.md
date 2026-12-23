# Official starter notes

## Drawing with LLMs Starter Notebook

- Demonstrates Kaggle Packages.
- Submission is a `Model` class with `predict()`.
- Scoring installs the package with internet disabled.

## Getting Started with Gemma 2

- Loads a local Gemma 2 checkpoint and asks the model to emit SVG.
- Uses an allowlist of SVG elements and attributes.
- Still requires a sanitizer because LLMs often emit illegal tags such as `<text>`.

## Picgen mapping

- Local and notebook entrypoints both construct `picgen.model.Model`.
- `backend=auto` uses local diffusion weights when torch/diffusers and a snapshot exist; otherwise it uses the template backend so the interface stays runnable offline.
- All outputs pass through `ensure_valid_svg`.
