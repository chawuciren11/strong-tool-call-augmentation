# Validation

Validated with Python 3.11 on 2026-12-03.

- 18 unit/integration tests passed, including HTTP mock generation/export,
  authentication errors, request deadlines, history boundaries, and input checks.
- Built a wheel and installed it into an isolated environment. Re-ran the tests
  outside the source directory against the installed package.
- Compared all 87 selected Inkling request payloads from the v2.4 four-trajectory
  experiment against the packaged request builder with identical model, prompt,
  and salt: 87/87 identical. The prompts are unchanged.
- Source files checked for local absolute paths and recognizable credentials.

This packaging validation does not claim new model-quality results. The generic
API adapter was exercised with a local mock server; provider-specific compatibility
still depends on the remote service. The original v2.4 model experiment is not
included in the repository.
