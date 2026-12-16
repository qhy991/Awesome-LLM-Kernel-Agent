## Evidence for a study update

Choose the applicable section and delete the other. Please keep the original report ID. Link to public sources and omit private correspondence.

### Supply a missing full text

- Give the S identifier from the retrieval gap list in `survey/results/unretrieved.csv` and the paper title.
- Link a complete, lawfully accessible version. Give its version number or date and explain any title or author changes.
- Identify the pages that describe the method, hardware, checks and evaluation. Note any matching report already in the index.
- Leave the original retrieval decision intact. The full text needs a new eligibility decision before entering a later analysis.

### Correct an annotation

- Identify the R or S record, the version you read, the field and the proposed change from its current value.
- Give the page, section, table or figure that supports the change. For a system with several experiments, identify the exact workload and implementation.
- Explain how the change follows the field definitions in the survey README. For an optimizer, distinguish what the agent edits from what the evaluator times.
- If editing data, update the source row and run `python survey/analyze.py`. Summarize which counts or claims change. If you are submitting evidence only, no rebuild is needed.
