# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

<!-- insertion marker -->
## [0.8.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.8.0) - 2026-12-21

<small>[Compare with 0.7.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.7.0...0.8.0)</small>

### Docs

- archive base-for-every-module and sync its specs ([cbd3ce7](https://github.com/georgedouzas/imbalanced-learn-extra/commit/cbd3ce7176a188e12d8c63e964728f4368ca7295) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- shorten the docstring of the types module ([169659e](https://github.com/georgedouzas/imbalanced-learn-extra/commit/169659eabb5fc2f9ef6b718dc238c5995551b573) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Code Refactoring

- give every module a base class from its _base module ([554516c](https://github.com/georgedouzas/imbalanced-learn-extra/commit/554516c4a02e7fef471fa7f75a9060e87c38a3f5) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- name the shared types by their kind ([d58ed37](https://github.com/georgedouzas/imbalanced-learn-extra/commit/d58ed37de1f400ca60449dd41bf458f3c7c2c0dc) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- declare the protocol methods with their signatures ([07b988a](https://github.com/georgedouzas/imbalanced-learn-extra/commit/07b988a8dd95135dfe0f26a22058f224ee938084) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## [0.7.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.7.0) - 2026-12-17

<small>[Compare with 0.6.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.6.0...0.7.0)</small>

### Bug Fixes

- keep every neighbor of a NearestNeighbors object in small clusters ([b362d01](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b362d01fb01589c956846274a2bac12c173cbfa2) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- archive group-by-method and sync its specs ([b854d29](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b854d2954a3adc258cd909746f703197a6a10260) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- archive refactor-to-base-classes and sync its specs ([0a43d54](https://github.com/georgedouzas/imbalanced-learn-extra/commit/0a43d54690e1136f7624c90621624c4d9f465cef) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- keep the pipeline oversampler in the refactor plan ([43e0761](https://github.com/georgedouzas/imbalanced-learn-extra/commit/43e07611d8f0a89411abbda215ae706f9e53d056) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- plan the refactor to shared base classes ([e32f8fe](https://github.com/georgedouzas/imbalanced-learn-extra/commit/e32f8feae86b60a781a48991fd097bdea0b91235) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Code Refactoring

- move base classes to _base modules and merge needless modules ([4490648](https://github.com/georgedouzas/imbalanced-learn-extra/commit/44906484bf12e6a42426097aa2e4010fda0e7bc3) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.7.0 ([df699ce](https://github.com/georgedouzas/imbalanced-learn-extra/commit/df699ce941fe15113db84a3bbb198621217e6cec) by georgedouzas).

## [0.6.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.6.0) - 2026-12-15

<small>[Compare with 0.5.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.5.0...0.6.0)</small>

### Features

- add text oversampling in embedding space ([504fdab](https://github.com/georgedouzas/imbalanced-learn-extra/commit/504fdabffde1e6e16c31b05fd3d61833e218ac83) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add EPIC LLM oversampling for mixed-type tabular data ([0428086](https://github.com/georgedouzas/imbalanced-learn-extra/commit/04280868468d284bbb082bb8a86ce6ec04e46b14) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- optimize text prompts against held-out real texts ([db76166](https://github.com/georgedouzas/imbalanced-learn-extra/commit/db76166c1e3b9d3990335158c42c9e8a71995645) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add curated oversampling by training dynamics ([773728b](https://github.com/georgedouzas/imbalanced-learn-extra/commit/773728b38838ba7279aab955b225515bc1961506) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add generative oversampling with a conditional GAN, ForestFlow, and adversarial random forests ([2a99ca5](https://github.com/georgedouzas/imbalanced-learn-extra/commit/2a99ca534ed81130b2f793d48d770307edb40c9f) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add Simplicial SMOTE and its borderline and ADASYN variants ([6747e32](https://github.com/georgedouzas/imbalanced-learn-extra/commit/6747e32df82678cf61dcc1cadf9dfeab126e0856) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add BoxPlotRelevance to fix the relevance across cross-validation folds ([ca0748d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/ca0748d9746601e5e61cd91d0cdbad5a4e4e7fc4) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- cover text oversampling, prompt optimization, and the LLM tools in the README and guide ([9947e14](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9947e14a0cd3dbfc377d4d55908e8ecb4530ea3e) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- archive add-embedding-oversampler and sync its specs ([4119fc8](https://github.com/georgedouzas/imbalanced-learn-extra/commit/4119fc8f23d8e3ad5045cc95c91ed8cdc72a06ab) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- state the purpose of the test-suite spec ([b390b0f](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b390b0ff7c7ac6a0789e6c25a60fe3cc8c863014) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- drop an unchecked claim from the generative oversampler plan ([191e846](https://github.com/georgedouzas/imbalanced-learn-extra/commit/191e84639130d82969ae0aac9a517068fe53ebdc) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- add the conditional GAN oversampler to the generative oversampler plan ([7a9e30a](https://github.com/georgedouzas/imbalanced-learn-extra/commit/7a9e30af2809c4d3ec07a5aeb1d23fb71a533881) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- document the trade-off of restricting Geometric SMOTE to the data ([9d5d76d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9d5d76d0d03904c6cae35704b533e94678387953) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- plan keeping Geometric SMOTE values within the data ([70df17c](https://github.com/georgedouzas/imbalanced-learn-extra/commit/70df17cd4c8b0fbca2e02c9ee55550961154b413) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- say when to oversample and when to tune the threshold instead ([d5f341e](https://github.com/georgedouzas/imbalanced-learn-extra/commit/d5f341e7e9d32f0be1a716d5a9ba051e0dd35fb9) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- fix the failing examples of the user guide and run them in the test suite ([d62f137](https://github.com/georgedouzas/imbalanced-learn-extra/commit/d62f137650a0cde491217b4489bb83fe1e5278f8) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- plan a fitted relevance for cross-validation ([33946e2](https://github.com/georgedouzas/imbalanced-learn-extra/commit/33946e2f46ebf6c221bdf467252bda8ae2013ef8) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Code Refactoring

- make PromptGenerator.refine public and give every spec a purpose ([b44849a](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b44849a1ef45a6a2d1280751d93d8e9852250712) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- place prompt optimization by task and data type ([f9ba466](https://github.com/georgedouzas/imbalanced-learn-extra/commit/f9ba4667a1dc932e4b0181d8f836fcbe5b52d189) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- move Simplicial SMOTE into the SMOTE family ([53669ca](https://github.com/georgedouzas/imbalanced-learn-extra/commit/53669cad6d9be0c5cd096d24701a7e067211237e) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Tests

- pass the suite on the lowest supported dependency versions ([df29b37](https://github.com/georgedouzas/imbalanced-learn-extra/commit/df29b37b19a0424ac44012bf7e3b9e1d562b6488) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- reach the package only through its public surface ([0ab0fa7](https://github.com/georgedouzas/imbalanced-learn-extra/commit/0ab0fa7dd17d0341dfa43459f45666f24adb61b5) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.6.0 ([3433451](https://github.com/georgedouzas/imbalanced-learn-extra/commit/3433451211c3328f836eb76474f7179c98d7c7df) by georgedouzas).

## [0.5.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.5.0) - 2026-12-13

<small>[Compare with 0.4.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.4.0...0.5.0)</small>

### Features

- add regression oversampling through RegressionOverSampler ([7fd905d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/7fd905dd90dbe238d05c1b211cfd5083793be8b0) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- plan regression oversampling through RegressionOverSampler ([e8f9242](https://github.com/georgedouzas/imbalanced-learn-extra/commit/e8f9242b34ad7bd8329715e609f36d9c831d00b8) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Cite the JORS software paper as the main reference of the package ([acf461e](https://github.com/georgedouzas/imbalanced-learn-extra/commit/acf461e903d67da6ce5956202b17a82e5059c622) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.5.0 ([6ebc69e](https://github.com/georgedouzas/imbalanced-learn-extra/commit/6ebc69e68010a567e5551d4e6c4fe4f399eb3312) by georgedouzas).

## [0.4.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.4.0) - 2026-12-13

<small>[Compare with 0.3.0](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.3.0...0.4.0)</small>

### Features

- Add text oversampling with pluggable generators and shared filters ([87f0478](https://github.com/georgedouzas/imbalanced-learn-extra/commit/87f0478e76e542fd1f2e7e53b3178352afabf8fd) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Group the package by data type and algorithm family ([fa2287b](https://github.com/georgedouzas/imbalanced-learn-extra/commit/fa2287b274bd5f82e22b8d2581747068a610f94c) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- Make the prompt generator's refine private in the prompt optimization plan ([36656a9](https://github.com/georgedouzas/imbalanced-learn-extra/commit/36656a9bba6040f7b7b4486f5f56aa9b01821667) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Benchmark text oversampling and archive add-text-oversampling ([a46f2e9](https://github.com/georgedouzas/imbalanced-learn-extra/commit/a46f2e92d4658a0e9ae673b4429a92afdc9c70ef) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Archive restructure-by-data-type and sync its specs ([e76bcf4](https://github.com/georgedouzas/imbalanced-learn-extra/commit/e76bcf4b9c439ba9e551da6e3519c4efdd7744dc) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Plan grouping the package by data type and algorithm family ([a219e74](https://github.com/georgedouzas/imbalanced-learn-extra/commit/a219e741d3c67b89d7ebd4b1678325dec6addec5) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Restructure the text oversampling changes around one sampler with pluggable generators ([8b791f7](https://github.com/georgedouzas/imbalanced-learn-extra/commit/8b791f7bdaabcf30fa255425e5a9784ded0edc3a) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Code Refactoring

- Consolidate the type aliases in _types with consistent names ([45be7cf](https://github.com/georgedouzas/imbalanced-learn-extra/commit/45be7cf62379b0e714b713911f0ca980728621b3) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Seed each cluster job inside generate_in_cluster and drop _seed ([0bf1902](https://github.com/georgedouzas/imbalanced-learn-extra/commit/0bf1902061ea89a7b718f1f1f44cfc7e093ac312) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.4.0 ([b350bb1](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b350bb1a650bc363887bc8adce3140994b492143) by georgedouzas).

## [0.3.0](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.3.0) - 2026-12-11

<small>[Compare with 0.2.11](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.11...0.3.0)</small>

### Features

- Select GeometricSMOTE categorical features by detection or name, with a configurable encoder ([372c788](https://github.com/georgedouzas/imbalanced-learn-extra/commit/372c788da11d32b452d161772b18e86924e3a767) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Cluster mixed data through a transformer in ClusterOverSampler ([4772787](https://github.com/georgedouzas/imbalanced-learn-extra/commit/4772787fa447e1ea22d991112ec7f14062a319ea) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Expose MiniSom's sigma decay, PCA initialization, and iteration count in SOM ([c62841e](https://github.com/georgedouzas/imbalanced-learn-extra/commit/c62841e050e966158622f4df6c08f9ac91e29e88) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Declare parameter constraints and pass the scikit-learn and imbalanced-learn estimator checks ([2ca233d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/2ca233d29e5a5f4207fc5ec112e5f0fc79ce6f77) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Support sparse matrices and arrays in every sampler that declares it ([a542be6](https://github.com/georgedouzas/imbalanced-learn-extra/commit/a542be6a2994b6fe078228d66d69ab998fb75685) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Add a sampling_strategy parameter to ClusterOverSampler ([9f66c43](https://github.com/georgedouzas/imbalanced-learn-extra/commit/9f66c43550bb461cff352e3a7700ae6a288cd61b) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Add n_jobs to KMeansSMOTE, SOMO, and GeometricSOMO ([6dd76e6](https://github.com/georgedouzas/imbalanced-learn-extra/commit/6dd76e6be44a9cdac2aca96be5a9605d2f9198cc) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Bug Fixes

- Correct the type annotations of data, labels, and estimator parameters ([0c49069](https://github.com/georgedouzas/imbalanced-learn-extra/commit/0c490696c7ec21c323caf1132cc1ec80580eb7cb) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- Archive the nine OpenSpec changes of the API gaps block ([b7f4ec9](https://github.com/georgedouzas/imbalanced-learn-extra/commit/b7f4ec9c02259947d802676dcf0b1fe980d3c796) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Document how KMeansSMOTE differs from imbalanced-learn's KMeansSMOTE ([c84eac5](https://github.com/georgedouzas/imbalanced-learn-extra/commit/c84eac5a5fae03dae2f5d53556f8d4bf7c5fa47b) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Archive the six fixed OpenSpec changes released in 0.2.11 ([846e75d](https://github.com/georgedouzas/imbalanced-learn-extra/commit/846e75ddbde22d5815f5e40741233b82037afb65) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.3.0 ([41ceac8](https://github.com/georgedouzas/imbalanced-learn-extra/commit/41ceac8bd2b98830748d0d5efa4775cedc81bf05) by georgedouzas).

## [0.2.11](https://github.com/georgedouzas/imbalanced-learn-extra/releases/tag/0.2.11) - 2026-12-09

<small>[Compare with 0.2.10](https://github.com/georgedouzas/imbalanced-learn-extra/compare/0.2.10...0.2.11)</small>

### Bug Fixes

- Raise the dependency floors to the oldest working versions and test them in CI ([13f14d2](https://github.com/georgedouzas/imbalanced-learn-extra/commit/13f14d249e1705179ced4e6d3e57b009e390b4ed) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Scale GeometricSMOTE categorical encoding per class like SMOTENC ([5d94fff](https://github.com/georgedouzas/imbalanced-learn-extra/commit/5d94fffb8918fcb5a8e05e95ede49719059f3402) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Derive SOM cluster adjacency from MiniSom's unit coordinates ([2d71de0](https://github.com/georgedouzas/imbalanced-learn-extra/commit/2d71de0e0e87f0a9ff0f50e0c4841a6c72a1b223) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Seed each cluster job independently from the sampler's random state ([70d6e53](https://github.com/georgedouzas/imbalanced-learn-extra/commit/70d6e53940088368f2f554cff0570dfbcfbc7d33) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Give a class its whole share inside its clusters when it has no adjacent cluster pair ([6318922](https://github.com/georgedouzas/imbalanced-learn-extra/commit/63189224990d85a74d61e86d9281d30171592a11) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Honor every sampling strategy with exact counts in clustering-based samplers ([a3537af](https://github.com/georgedouzas/imbalanced-learn-extra/commit/a3537afcfabbaeecf511aed9447459411dbcbf97) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Docs

- Plan fixes and new oversamplers as OpenSpec changes ([15e9bf5](https://github.com/georgedouzas/imbalanced-learn-extra/commit/15e9bf5ef26b332f1727297e59ff8f01c56f0afc) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

### Chore

- Release 0.2.11 ([2087429](https://github.com/georgedouzas/imbalanced-learn-extra/commit/20874294ec916c25b345f01af048e9a71cc44c4c) by georgedouzas).
- Add OpenSpec agent skills ([2543088](https://github.com/georgedouzas/imbalanced-learn-extra/commit/254308843c0924ced1df813529235c1283fbe7ba) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
- Update copier template to 2.4.0 and support Python 3.15 ([a698637](https://github.com/georgedouzas/imbalanced-learn-extra/commit/a69863770b4740afbeb981dfe187826fe91a3e18) by georgedouzas). Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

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
