## Why

The documentation presents oversampling as a general fix for imbalance. Recent evidence narrows where it helps.

- Elor and Averbuch-Elor, "To SMOTE, or not to SMOTE?" (<https://arxiv.org/abs/2201.08528>, 2022), found on 73
  datasets that balancing helps weak classifiers but not strong ones such as gradient-boosted trees, that tuning the
  decision threshold works as well, and that random oversampling matches SMOTE variants.
- van den Goorbergh et al., "The harm of class imbalance corrections for risk prediction models" (JAMIA 2022,
  doi:10.1093/jamia/ocac093), found that imbalance corrections ruin calibration without improving AUC.

Users should know when the library's samplers are the right tool and when threshold tuning or class weights are.

## What Changes

- Add a user guide section on when to oversample: weak and local learners, pipelines where the threshold cannot be
  tuned, and samplers that add information from outside the data, such as the LLM and generative samplers.
- State plainly that oversampling distorts predicted probabilities, and point to `TunedThresholdClassifierCV` and
  `CalibratedClassifierCV` in scikit-learn.
- Add an example comparing an oversampler with threshold tuning on a weak and a strong classifier.

## Capabilities

### New Capabilities

### Modified Capabilities

## Impact

- Documentation only.
