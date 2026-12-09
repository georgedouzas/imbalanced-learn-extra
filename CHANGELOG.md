# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

<!-- insertion marker -->
## [0.2.11](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.11) - 2026-12-09

<small>[Compare with 0.2.10](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.10...0.2.11)</small>

### Bug Fixes

- Raise the dependency floors to the oldest working versions and test them in CI ([585d515](https://github.com/georgedouzas/imbalanced-learn-extra/commit/585d515e7e6a438c02d0797143f43fd900af310c) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Scale GeometricSMOTE categorical encoding per class like SMOTENC ([ae67096](https://github.com/georgedouzas/imbalanced-learn-extra/commit/ae67096b61733e3cedd63dc05de2a48f6f4841d1) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Derive SOM cluster adjacency from MiniSom's unit coordinates ([0385574](https://github.com/georgedouzas/imbalanced-learn-extra/commit/03855747998a2d5c45e20797c82302154ac1062d) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Seed each cluster job independently from the sampler's random state ([71fc483](https://github.com/georgedouzas/imbalanced-learn-extra/commit/71fc4836ba74c3f372eca8b0d9936e5b2b70ef0a) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Give a class its whole share inside its clusters when it has no adjacent cluster pair ([4d617f9](https://github.com/georgedouzas/imbalanced-learn-extra/commit/4d617f9a980ec6d26f8f63c03f78476badf36e86) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Honor every sampling strategy with exact counts in clustering-based samplers ([b228d32](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b228d323a9bc41094e68b859c5e137ccc7ed8601) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- Plan fixes and new oversamplers as OpenSpec changes ([9b87154](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9b87154fa6a19d4a213940a180c2e72c08d2e5c7) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Add OpenSpec agent skills ([90eb8a5](https://github.com/georgedouzas/imbalanced-learn-extra/commit/90eb8a51c63abff0f43247632e581e53b3664427) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Update copier template to 2.4.0 and support Python 3.15 ([303e85a](https://github.com/georgedouzas/imbalanced-learn-extra/commit/303e85a537a89714ce870069043c9affb1cc4760) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## [0.2.10](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.10) - 2025-10-20

<small>[Compare with 0.2.9](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.9...0.2.10)</small>

### Docs

- Add user support section ([40c5a02](https://github.com/georgedouzas/imbalanced-learn-extra/commit/40c5a020430f2f2ec10b1c985981a4ebeea9dbb3) by georgedouzas).
- Change licence type ([b4bcb96](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b4bcb961b3f9dcc0ccf38b1b5a345120e56ea803) by georgedouzas).

### Chore

- Release 0.2.10 ([9e523b8](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9e523b84af629f5a7dc85c419528d835a5774bce) by georgedouzas).
- Fix check warnings ([fdedb6d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/fdedb6d656916f5ac6213cf0d27b0f718496c5ea) by georgedouzas).
- Support Python 3.13 ([5047f3f](https://github.com/georgedouzas/imbalanced-learn-extra/commit/5047f3f8111bb751c02eed0a541974bf6854b72c) by georgedouzas).

## [0.2.9](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.9) - 2025-02-05

<small>[Compare with 0.2.8](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.8...0.2.9)</small>

### Chore

- Release 0.2.9 ([e6c2b0c](https://github.com/georgedouzas/imbalanced-learn-extra/commit/e6c2b0c396a5408b3b49db2780ba7bc52e80d867) by georgedouzas).
- Update GitHub docs actions ([b22102f](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b22102fd44a5c310e7cd911d7845a2cadd0b88b0) by georgedouzas).

## [0.2.8](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.8) - 2025-02-05

<small>[Compare with 0.2.7](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.7...0.2.8)</small>

### Chore

- Release 0.2.8 ([51a6345](https://github.com/georgedouzas/imbalanced-learn-extra/commit/51a6345138112511af03dc7858e68cdfd54c7a69) by georgedouzas).
- Update GitHub actions ([d09a8ca](https://github.com/georgedouzas/imbalanced-learn-extra/commit/d09a8ca215328e73403753fe86615f8cd55023cb) by georgedouzas).

## [0.2.7](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.7) - 2025-02-05

<small>[Compare with 0.2.6](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.6...0.2.7)</small>

### Docs

- Fix headers and data validation warning ([f794dd6](https://github.com/georgedouzas/imbalanced-learn-extra/commit/f794dd6a86659d91532223df83d421badbdba38c) by georgedouzas).

### Chore

- Release 0.2.7 ([112d9b1](https://github.com/georgedouzas/imbalanced-learn-extra/commit/112d9b1b8c03f56b6b44167b938d6c1a97da77d9) by georgedouzas).

## [0.2.6](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.6) - 2025-01-26

<small>[Compare with 0.2.5](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.5...0.2.6)</small>

### Bug Fixes

- Set majority samples default value to zero ([866fe53](https://github.com/georgedouzas/imbalanced-learn-extra/commit/866fe533edd54cde52fb96356b4e848c4f7e7ab2) by georgedouzas).
- Remove assertion of `n_jobs` ([6b36a66](https://github.com/georgedouzas/imbalanced-learn-extra/commit/6b36a662a12abfd0b13067f20fb9990c2246d053) by georgedouzas).
- Remove `n_jobs` parameter ([1222a53](https://github.com/georgedouzas/imbalanced-learn-extra/commit/1222a53063e7aa0757ffcb655996c9e84b82c361) by georgedouzas).

### Chore

- Release 0.2.6 ([5665a38](https://github.com/georgedouzas/imbalanced-learn-extra/commit/5665a38a76ba1d0483dc3c26f69c948aeab9bba0) by georgedouzas).
- Fix typing errors ([3b27fbf](https://github.com/georgedouzas/imbalanced-learn-extra/commit/3b27fbf123913d0479a2e85f4d225abd78746b62) by georgedouzas).
- Update `imbalanced-learn` ([637bfad](https://github.com/georgedouzas/imbalanced-learn-extra/commit/637bfadf6629a35b6715e5dd568759e05e6c408f) by georgedouzas).

## [0.2.5](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.5) - 2024-11-07

<small>[Compare with 0.2.4](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.4...0.2.5)</small>

### Docs

- Modified docstring ([d414e64](https://github.com/georgedouzas/imbalanced-learn-extra/commit/d414e6454bcd19847af073b2ca878854d9eee06d) by georgedouzas).

### Chore

- Release 0.2.5 ([e4cde7d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/e4cde7dd7a3bb816dfba89af09611e017347f5e6) by georgedouzas).
- Update MiniSom to fix breaking API changes ([2cae40f](https://github.com/georgedouzas/imbalanced-learn-extra/commit/2cae40fcc52270a844d1bca733a400ae47de52d1) by georgedouzas).

## [0.2.4](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.4) - 2024-10-26

<small>[Compare with 0.2.3](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.3...0.2.4)</small>

### Bug Fixes

- Adjust SOM parameters to MiniSom latest version ([f4c9df4](https://github.com/georgedouzas/imbalanced-learn-extra/commit/f4c9df4caf959a9b0df2ed99dfdfa0526396150c) by georgedouzas).

### Docs

- Add information for inactive status ([1516061](https://github.com/georgedouzas/imbalanced-learn-extra/commit/151606150227f581cb0b92e124e6f5e823a09a1c) by georgedouzas).

### Style

- Apply black modified configuration ([bf4223d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/bf4223d56f406ea23d302c6e7bc2f1409f2c231c) by georgedouzas).

### Chore

- Release 0.2.4 ([4de18cc](https://github.com/georgedouzas/imbalanced-learn-extra/commit/4de18ccf72b0fe786c25184412e5caf2a04df4e3) by georgedouzas).
- Modify GitHub actions workflow and add dependencies ([8aa7f97](https://github.com/georgedouzas/imbalanced-learn-extra/commit/8aa7f97a6355f090837a9e2ceba8611df7112632) by georgedouzas).
- Use new safety API ([3e883b0](https://github.com/georgedouzas/imbalanced-learn-extra/commit/3e883b06e69d60ee956bf98177afb26117b5e899) by georgedouzas).
- Update copier template to v0.11.0 ([9c2be6b](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9c2be6b3bd118555cab4b6c54e9021dde2619b4e) by georgedouzas).
- Sort imports ([8c25d2a](https://github.com/georgedouzas/imbalanced-learn-extra/commit/8c25d2a623a7976dea86e6e07db5cc1f45a179e4) by georgedouzas).
- Merged with geometric-smote repo ([f7df642](https://github.com/georgedouzas/imbalanced-learn-extra/commit/f7df6427d0c69e20e3616773722263709c4061d9) by georgedouzas).

## [0.2.3](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.3) - 2023-12-02

<small>[Compare with 0.2.2](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.2...0.2.3)</small>

### Docs

- Fix scikit-learn link ([3d74b1b](https://github.com/georgedouzas/imbalanced-learn-extra/commit/3d74b1b3443045c7bfb58b2e9520427a2cfc78af) by georgedouzas).

### Chore

- Release 0.2.3 ([7b96a07](https://github.com/georgedouzas/imbalanced-learn-extra/commit/7b96a0712a14274c4f37dc9c44acd4ac57417b4a) by georgedouzas).

## [0.2.2](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.2) - 2023-12-02

<small>[Compare with 0.2.1](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.1...0.2.2)</small>

### Docs

- Fix typo ([84f4738](https://github.com/georgedouzas/imbalanced-learn-extra/commit/84f4738bcf3d28b342c7d7ddd07e0d32856d25e3) by georgedouzas).

### Chore

- Release 0.2.2 ([7aa8d9c](https://github.com/georgedouzas/imbalanced-learn-extra/commit/7aa8d9c94372b83195b79ba357a21d74ec1aa1a6) by georgedouzas).

## [0.2.1](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.1) - 2023-12-02

<small>[Compare with 0.2.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.0...0.2.1)</small>

### Chore

- Release 0.2.1 ([8734fb6](https://github.com/georgedouzas/imbalanced-learn-extra/commit/8734fb609f65586c007f2f9d8cea8915d10625fe) by georgedouzas).
- Remove Python 3.9 from CI ([c1aeb9b](https://github.com/georgedouzas/imbalanced-learn-extra/commit/c1aeb9be9e4004ced4c50627ca0284d4c71dc6f7) by georgedouzas).
- Restructure project with copier template ([73b3280](https://github.com/georgedouzas/imbalanced-learn-extra/commit/73b32804165ef6875382c85c42a5000ad27e53b4) by georgedouzas).

## [0.2.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.0) - 2022-03-12

<small>[Compare with 0.1.3](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.1.3...0.2.0)</small>

## [0.1.3](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.1.3) - 2019-12-14

<small>[Compare with 0.1.2](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.1.2...0.1.3)</small>

## [0.1.2](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.1.2) - 2019-07-09

<small>[Compare with first commit](https://github.com/georgedouzas/imbalanced-learn-extra/compare/801d7f49ebce70a48a7d9e30d5820765b5a1d511...0.1.2)</small>
