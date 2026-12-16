# Independent reading instructions

Use only this packet and the linked versions until the first pass is complete. Read the full report, including the methods, evaluation and appendices. Work independently of the existing survey and its authors' labels. The unit is a paper. Complete every row of ratings.csv. Preserve the case code, title and source. Use the exact category codes below. Record page, section, figure or table locations for each judgment in evidence. Use notes to flag ambiguities, including checks and timings that refer to different workloads. Preserve the unadjudicated return.

- **scope** records the broadest edit the optimizer may make. Use knob for exposed choices within a fixed template, kernel for a single operator interface including a fixed chain, graph for control over fusion or dependencies between kernels, and engine for a runtime policy or changes across an application stack. A fast full model alone does not imply engine edits.
- **learning** records weight updates in this work. Use frozen if only prompts, memory or search change, fit for supervised updates, distillation or a learned predictor, and rl for reward or preference optimization. Policy learning takes precedence when several are used.
- **endpoint** records the broadest direct candidate measurement. Use none for no timing, local for standalone kernels or benchmark fragments, model for a complete application, training step, forward pass or decode path, and service for a serving path or component with a request-level measurement. Identify estimates separately.
- **strong** is Y for a timed comparison with an optimized reference, including specialist libraries, a tuned starter, compiler or established engine. Eager alone is insufficient.
- **multi** is Y for performance or efficiency of candidates on two distinguishable physical accelerator models or variants. Repeated workers of one type, simulation alone, or a separate training device do not suffice. Retuning and separate workloads can qualify.
- **holdout** is Y if any correctness check uses input information withheld from the optimizer, including hidden seeds or fresh inputs tested before repair. A model training split, routine random inputs or unseen speed-only shapes do not qualify. Record feedback, later exposure and exact tests in notes.

For the last three fields use NR if the report does not establish the criterion. For strong or multi use NA only if the comparison is inapplicable, for example a study limited to untimed functional coverage. Do not convert an inaccessible article into NR. Flag it to the coordinator and keep the form incomplete until resolved.

Return the original CSV with ratings and evidence in UTF-8 before comparing judgments. Do not include names or affiliations in the form.
