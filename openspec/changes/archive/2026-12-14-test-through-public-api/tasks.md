## 1. Rewrite the tests

- [x] 1.1 `tabular/curation/test_dynamics.py` through `CuratedOverSampler`
- [x] 1.2 `tabular/llm/test_rows.py` and `tabular/llm/test_optimization.py` through `LLMTabularOverSampler`
- [x] 1.3 `tabular/smote/test_simplicial_smote.py` through the simplicial samplers
- [x] 1.4 `tabular/generative/test_generators.py` through the generators
- [x] 1.5 `text/embedding/test_parents.py` through `InterpolationGenerator`
- [x] 1.6 `text/generation/test_optimization.py` through `PromptGenerator` and `TextOverSampler`
- [x] 1.7 `regression/test_relevance.py` through `BoxPlotRelevance` and `RegressionOverSampler`
- [x] 1.8 `text/generation/test_prompt.py` refinement tests through `TextOverSampler`

## 2. Verification

- [x] 2.1 Check that no test imports a private module and that the coverage of every source module holds
- [x] 2.2 Remove the docstring examples of the helpers in private modules
