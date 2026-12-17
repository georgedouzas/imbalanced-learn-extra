# Tasks

Each group ends with the suite, the linters, and the recorded outputs of task 1.1 unchanged, and is one commit on
`development`.

## 1. Baseline

- [x] 1.1 Write a script outside the repository that records the outputs of every public sampler and generator for
  fixed seeds, on dense, sparse, mixed, and text data, and verify that two runs on the current code agree

## 2. Defects

- [x] 2.1 Clone `decoder` in `InterpolationGenerator.fit` as `decoder_`, and verify with a test that a refit after a
  spent budget samples again and that the passed decoder is unchanged
- [x] 2.2 Clone `prompt_optimizer` as `prompt_optimizer_` in the prompt optimization, and verify with a test that two
  fits record the same number of critiques
- [x] 2.3 Add and export `InvalidTemplateError`, check templates in `PromptOptimizationMixin` and the decoder from
  their declared fields, and verify with a test that a wrong template fails in every LLM component without a call
- [x] 2.4 Pass the working data of `TextOverSampler` as arguments, and verify with a test that `fit_resample` adds no
  private attribute
- [x] 2.5 Fit clones of the pipeline steps in `ClusterOverSampler`, and verify with a test that the scaler the caller
  passed is not fitted
- [x] 2.6 Document the copying of decoders and optimizers and the template fields in the user guide, and verify that
  its examples pass

## 3. Shared helpers and errors

- [x] 3.1 Add the dense conversion, the stacking, and `SEED_BOUND` to `utils` with tests, replace every copy, and
  verify with a search that `sparse.vstack` and `iinfo(np.int32)` appear in `utils` only
- [x] 3.2 Declare `generator` and `prompt_optimizer` with `HasMethods`, remove `MissingMethodError`, and verify that
  the tests expect `InvalidParameterError`

## 4. Clustering family

- [x] 4.1 Remove the deprecation warning of a pipeline `oversampler`, explain in the user guide and the docstring when
  to use a pipeline and when `transformer`, and verify with a test that no warning is raised and the output is
  transformed
- [x] 4.2 Extract the abstract `BaseClusterOverSampler`, keep the pipeline support in `ClusterOverSampler`,
  make `KMeansSMOTE` derive from the base, and verify with a test that `KMeansSMOTE` is not a `ClusterOverSampler`
- [x] 4.3 Extract `BaseSOMO` for `SOMO` and `GeometricSOMO`, and verify that `som_estimator` is resolved in one place
- [x] 4.4 Merge the modules into `_cluster`, `_distribution`, `_som`, and `_smote`, merge their tests the same way, and
  verify that the surface of `clover` is unchanged
- [x] 4.5 Split `SOM.fit` into the grid size, the training, and the labels, and verify that the SOM tests pass
- [x] 4.6 Remove the skips from the docstring examples of `SOMO` and `GeometricSOMO`, and verify that the doctests run
  them
- [x] 4.7 Update the purpose of the `cluster-oversampling` spec, which calls the samplers subclasses, and verify with
  `openspec validate --specs`

## 5. SMOTE family

- [x] 5.1 Rename `_BaseSimplicialSMOTE` to `BaseSimplicialSMOTE` with an abstract `_graph_neighbors`, and verify that
  the simplicial tests pass
- [x] 5.2 Split `GeometricSMOTE._make_geometric_samples` into the choice of the surface point and the generation of a
  sample, and verify that its recorded outputs are identical

## 6. Generators

- [x] 6.1 Add `BaseGenerator` and derive the three generators from it, and verify that their estimator checks pass
- [x] 6.2 Split `ConditionalGAN.fit` into the setup and the discriminator and generator steps, and verify that its
  recorded outputs are identical

## 7. Iterative and text samplers

- [x] 7.1 Add `BaseIterativeOverSampler` in `classification/_base.py`, and derive `CuratedOverSampler` and
  `GenerativeOverSampler` from it, and verify their recorded outputs and one shared warning format in their tests
- [x] 7.2 Derive `LLMTabularOverSampler` from it, and verify with a test that the warning reports the rows reached per
  class
- [x] 7.3 Add `BaseTextOverSampler` in `text/_base.py` with `check_texts` and `embed`, remove `_texts.py`, and verify
  the tests of `EmbeddingOverSampler`
- [x] 7.4 Derive `TextOverSampler` from both bases, and verify its recorded outputs and the order of its classes
- [x] 7.5 Rename `_round_size` to the public `round_size`, document it in the user guide, and verify with a custom
  refining generator in a test

## 8. Remaining module merges

- [x] 8.1 Merge `curation/_dynamics` and `tabular/llm/_optimization` into their samplers, merge their tests, and verify
  the suites of both families
- [x] 8.2 Merge `text/generation/_optimization` into `_sampler` and `_prompt`, `text/embedding/_parents` into
  `_generator`, and `text/llm/_calls` and `_templates` into `_base`, merge their tests, and verify that the six
  families hold 15 modules

## 9. Constitution and integration

- [x] 9.1 Amend the constitution to 3.2.0 with the rules in design.md, and verify that `src` follows them
- [x] 9.2 Run formatting, checks, the documentation build, and the tests on Python 3.11, 3.15, and the lowest
  dependency versions, and verify that all pass

## Workflow follow-up

- Archive the change, commit, and close its issue, if it has one.
