# Coding standards

For the reviewer. Anything a tool can check belongs in ruff, the type checker or a test.
If `REVIEW.md` exists, apply every item in it too.

## Tests
- A test checks behavior through a public function, never a private helper.
- An expected value comes from outside the code: a hand calculation, a published example or the spec.
- A test of random code sets the seed and states the tolerance.

## Experiments
- A comparison changes one thing.
- A claim names the metric, the number of groups, the number of seeds and the commit.
- The independent unit is named, such as the paper, and a whole unit stays in one split.
- Nothing is chosen on the test split.

## Code
- Names match `GLOSSARY.md`.
- Experiment settings live in configs, not in the code.
- An error stops the run. No `except` hides a failure.
