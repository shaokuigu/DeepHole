# Data

This repository does not include any dataset files or large intermediate artifacts.

## What should be placed here?

Please put the following large files locally under this `data/` directory (or any other directory you prefer, as long as you update the paths in the scripts):

- JSON Lines datasets (`*.json`)
  - e.g., `train_wordlevel_constraint.json`, `test_wordlevel_constraint.json`,
    `train_wordlevel_effective_size.json`, `test_wordlevel_effective_size.json`
- Intermediate results directory (`res/`)
  - produced by an earlier stage of the framework and used as additional features

## Notes

- All `*.json` files and the entire `res/` directory are excluded from GitHub because they are large.
- If you need access to these files to reproduce the experiments, please contact me.
- You may need to edit file paths in the scripts to match your local environment.