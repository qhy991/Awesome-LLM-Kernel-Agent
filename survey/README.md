# From Kernel Synthesis to Serving Performance

**A Survey of LLM Kernel Agents and Their Evaluation**<br>
Haiyan Qin · Beihang University · [haiyanq@buaa.edu.cn](mailto:haiyanq@buaa.edu.cn) · Revised 26 December 2026

What can an agent edit, what does the evaluator time, and when does a different baseline change the winner? We trace 256 reports, including 160 optimizer studies. The data below use a fixed snapshot. Haiyan Qin maintains the [live collection](../README.md) and its [Chinese edition](../README.zh-CN.md). The survey uses [commit 25170ff](https://github.com/qhy991/Awesome-LLM-Kernel-Agent/tree/25170ff5bee4ff6164cd0fc553cd6edc0936fac8) and a separate search across four sources. Later changes to the collection do not alter the survey results.

Of 125 studies limited to kernel edits, [nine time an integrated path](results/endpoints.csv), including three with request-level timings. A separate set of nine studies across all 160 optimizers reports an optimized baseline, multiple devices and some separation of correctness tests. Three reports belong to both sets. [The evidence for Table 6](data/witness.tsv) shows which observations refer to the same workload.

## Read the survey

[Complete preprint](main.pdf) · [Figure 1 with paper links](figures/lineage.pdf) · [256-report poster](exports/panorama.pdf) · [Editable tree](drawio/lineage.drawio) · [Evidence appendix](supplement.pdf)

Figure 1 follows 22 works. Appendices C and D document the arrows and affiliations. The poster uses the three-digit numbers in Appendix G. The standalone appendix has its own reference numbering.

<details>
<summary>Preview the research tree and author affiliations</summary>

[![Research tree of 22 works, with technical reuse, shared tasks and audits](exports/lineage.drawio.png)](figures/lineage.pdf)

</details>

## Explore and reproduce

[Download the offline explorer (ZIP)](https://github.com/qhy991/Awesome-LLM-Kernel-Agent/raw/refs/heads/main/survey/exports/study-index.zip) · [Browse 256 reports as CSV](results/atlas.csv) · [Full coding matrix](data/matrix.csv) · [Workload evidence](data/witness.tsv)

Extract the ZIP and open its single HTML file in a browser. In a local checkout open [results/index.html](results/index.html) directly. It works offline and exports matching rows. Expand a title for the paper, method, hardware, finding and page references. For example, filter **Edit** to Kernel and **Timer** to Service to see the three kernel studies with request-level measurements. Filter **B**, **D** and **H** to Y to see the nine reports documenting all three indicators. The indicators can come from different experiments.

| Field | How to read it |
| --- | --- |
| Edit / Timer | The broadest change the agent makes and the furthest endpoint the study measures |
| B / D / H | Optimized comparator, multiple hardware targets, separate correctness inputs |
| Y / NR / NA | Documented, unconfirmed, inapplicable. An empty field means the report is outside the optimizer analysis. |

Run all commands from the **survey** directory (`cd survey` from the repository root). Use [uv](https://docs.astral.sh/uv/) to verify the three pinned public files over HTTPS. The command compares the collection entries, starter and public timings. It never fetches a moving branch. The [offline alternative](#optional-verification-against-source-revisions) reads existing clones.

~~~sh
uv run --with json5 python verify_snapshots.py --online
~~~

To rebuild the tables and index from the deposited data, run the following command. It requires no GPU. The [analysis instructions](#recompute-the-evidence) also cover plain Python.

~~~sh
uv run --with numpy python analyze.py
~~~

## Cite the survey

```bibtex
@misc{qin2026kernelagents,
  author = {Qin, Haiyan},
  title = {From Kernel Synthesis to Serving Performance: A Survey of {LLM} Kernel Agents and Their Evaluation},
  year = {2026},
  month = dec,
  note = {Preprint, Beihang University},
  url = {https://github.com/qhy991/Awesome-LLM-Kernel-Agent/tree/main/survey}
}
```

## Contribute evidence

- **Locate a missing report.** We could not obtain complete copies of [17 reports](results/unretrieved.csv) during screening, including ParallelKernelBench (S1095), Hawkeye (S1084) and SynKer (S1083). Please provide a versioned public link and a page reference for the evaluation. These records remain outside the 256.
- **Correct an annotation.** Give the report ID, field, proposed value and source location. The [pull request template](../.github/PULL_REQUEST_TEMPLATE/survey.md) lists the evidence needed to check a change. Edit the source record in the matrix or the relevant data file. The tables and poster are generated from these records.

For a separate replication, give an independent reader only the [43-paper packet](exports/independent-review.zip) before they see the existing labels. See the [scoring protocol](#independent-human-check). No independent human ratings are included.

## Build the paper

[main.tex](main.tex) assembles the [abstract](abstract.tex), [survey](article.tex) and [appendices](evidence.tex). The [shared preamble](preprint.tex) supplies the author names, affiliation and PDF metadata for both documents. Both use the standard article class and the included BibTeX style. No publisher or journal has been assigned.

Use XeLaTeX and BibTeX in a TeX Live distribution with Libertine, Libertinus Math and Inconsolata. The supplied tables and vector figures suffice for compilation. The analysis and drawing tools are optional.

```sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
xelatex main.tex
```

Alternatively, use Tectonic.

```sh
tectonic main.tex
tectonic supplement.tex
```

The main PDF includes the appendices. To build a standalone appendix, compile [supplement.tex](supplement.tex) separately.

To create a standalone XeLaTeX source ZIP after building the paper, run `python export_arxiv.py . ../kernel-agents-arxiv.zip`. It embeds the resolved bibliography and tables in the sole top-level TeX file.

## Recompute the evidence

The scripts use Python 3.12. NumPy is sufficient for the numerical tables and classification index. The offline viewer is generated from the matrix and [its HTML template](explorer.template.html). No hardware measurements, network or private inputs are needed. The scripts regenerate results, not prose. Revisit the narrative and plot labels if the underlying decisions change.

```sh
python -m pip install numpy
python analyze.py
```

After changing the data and rerunning the analysis, refresh the offline download with `python -m zipfile -c exports/study-index.zip results/index.html`.

The [matrix](data/matrix.csv) owns the classifications and source pointers. The [original collection](https://github.com/qhy991/Awesome-LLM-Kernel-Agent/blob/25170ff5bee4ff6164cd0fc553cd6edc0936fac8/README.md) contains 160 placements of 158 records. The 137 seed manuscripts, 20 web resources and one redirect remain separately identifiable. The 119 new manuscripts give 277 matrix records, 256 with targeted full-text readings. Use depth equal to sections for the reading index and population equal to optimizer for the 160 reports in the coverage analysis. The 96 other manuscripts include five contextual reports inherited from the original collection. They do not enter the optimizer counts.

### Retrieval and selection

[Queries](data/queries.tsv) records all 19 successful requests, their search strings, caps and response counts. [Retrieval](data/retrieval.tsv) keeps the 2,044 hits in source and query order, including non-paper results. Source presence is computed from every match, including duplicates. The first matching row carries the report decision. The search ledger stores metadata and decisions without copying abstracts or redistributing source PDFs. OpenAlex and Semantic Scholar were rate-limited and do not contribute hits.

| Step | Count |
| --- | ---: |
| Raw hits | 2,044 |
| Non-submissions or incomplete records removed | 295 |
| Date exclusions | 17 |
| Repeated hits removed | 573 |
| Distinct records | 1,159 |
| Already in collection | 89 |
| Additional titles screened | 1,070 |
| Excluded at metadata screen | 920 |
| Full reports sought | 150 |
| Complete copy not obtained | 17 |
| Examined in full-text form | 133 |
| Excluded with a full-text reason | 14 |
| Included additions | 119 |

To rerun acquisition, install requests and run [retrieve.py](retrieve.py) from an empty directory. It caches responses under raw/ in the working directory. Use a fresh directory for a new search. Ranking, availability and versions may change. Live acquisition does not reconstruct the historical screen or make eligibility decisions. Source-specific tallies are in [sources.csv](results/sources.csv). A report may occur in several sources. Title screening and version resolution used model assistance. The process was retrospective and bounded by the queries and public access.

### Classification and sensitivity

| Field | Interpretation |
| --- | --- |
| id, canonical_id, origin | R keys follow collection order. S keys identify candidate groups in the extension. Missing numbers are expected. R060 redirects to R024. |
| list_lines, list_title, list_url, list_topic | Collection provenance. Blank for search additions. |
| title, short_name, authors, id_year, read_url, additional_url | Source metadata, display label and consulted version. Use date and date_basis for chronology. |
| date, date_basis | arXiv submission, Crossref issue date or proceedings year only. The year-only record is printed separately. |
| kind | Main contribution, one of opt, bench, analysis, verify, support or context. |
| scope | knob for fixed-template parameters, kernel for an operator or fixed chain, graph for choosing multiple-operation boundaries or schedules, engine for runtime or whole-program policy. |
| learning | frozen for fixed weights, fit for supervised or auxiliary fitting and rl for reward or preference optimization, including R080. |
| endpoint | none for no confirmed timer, local for isolated or simulated workloads, model for an integrated application, model forward pass, training step or decode path and service for request-level measurement. |
| strong, multi, holdout | B, D and H. Y means documented, NR unconfirmed and NA inapplicable. All optimizers remain in the primary denominator. |
| replay, replay_source | Narrow service indicator for measured replay of recorded sessions or production traffic. |
| method, feedback, target, workload, check, baseline, finding, locator, depth | Evidence and limitations. Locations refer to the consulted document. Sections means targeted examination of full text, not line-by-line reading. |

The [recode](data/recode_independent.tsv), [seven differences](data/recode_differences.tsv) and [separate H check](data/holdout.tsv) concern the 79 original optimizer reports. They measure consistency across model-assisted readings. The [expansion analysis](results/expansion.csv) reconstructs the earlier coding, resolves three changes, then adds 81 optimizers. Its ML-only row removes non-ML application timings while retaining every report. The conservative H row drops R077, R092, R100 and S0465 from the positives. The next row also removes R002, where the withheld examples validate a proxy.

[Witnesses](data/witness.tsv) separate the nine optimizer reports with all three flags from benchmark S0484. In [the summary](results/summary.json), the nine optimizers have zero confirmed matches, one conditional match under a relaxed task-quality criterion and eight unconfirmed cases. The positive benchmark control uses device-specific regeneration. [Target-specific rates](data/hardware.tsv) are the four published cells of its Table 14. [Device gaps](results/device_gap.csv) use the rounded percentages. [Policy screening](data/ranking_screen.tsv) records all 29 eligibility decisions. [Level 2](data/level2.csv) gives the two policy margins from R066. [Industry sources](data/industry.tsv) records the four WeChat references, the publisher reports and the pinned Chitu guide. These are contextual sources outside the research counts.

## Method comparison and coverage

[Representative systems](data/representatives.tsv) contains the 30 rows of the methods table. Join id to the [matrix](data/matrix.csv) for the consulted version and passage locations. Scope headings come from the matrix. The table gives selected examples of controls and signals, without claiming that every listed check runs on every device.

[Seed overlap](results/seed_overlap.csv) links each of 137 seed papers to its electronic sources, if any. The five flags represent literal title vocabulary. [Retrieval sensitivity](results/retrieval_sensitivity.csv) shows how the service, engine and joint counts change if only electronically returned records are retained. These are descriptive checks on a bounded search.

[Quarterly counts](results/quarters.csv) use the recorded dates, with R073 in its own year-only row. [Target tags](results/target_tags.csv) and [the plotted counts](results/target_counts.csv) cover all 160 optimizers. Tags summarize explicit platform and language mentions in the matrix target field. They are separate multi-label projections. A missing tag means the selected term was absent from this field. Hardware named solely as training infrastructure is excluded for S0186, S0468 and S0470. The matching expressions are in analyze.py. GPU models count toward their vendor. CUDA does not imply a particular GPU. Triton Inference Server does not imply the kernel language. No device by language pairing is inferred.

### Additional systems titles

On 26 December we checked the [OSDI 2025](https://www.usenix.org/conference/osdi25/technical-sessions) and [2026](https://www.usenix.org/conference/osdi26/technical-sessions) technical sessions and the EuroSys [2025](https://2025.eurosys.org/accepted-papers.html) and [2026](https://2026.eurosys.org/papers.html) lists. We used distinct presentation titles per OSDI program, excluding the keynote, and title cells from the EuroSys tables. [The ledger](data/systems_titles.tsv) retains 412 titles. The screen column gives the apparent topic of each hit. A blank means no keyword matched.

The case-insensitive filter matches whole words serving, inference, kernel, kernels, agent, agents, agentic, CUDA, Triton, vLLM and SGLang. It also accepts megakernel with an optional space or hyphen. [The counts](results/systems_screen.csv) reproduce the 64 hits. We looked for titles that identify an LLM as the optimizer of an accelerator program or serving engine. None clearly qualified on title alone. This check cannot establish recall or exclude a relevant method described only in the text. It leaves the four-source search and all study denominators unchanged.

## Independent human check

The [review script](manual_review.py) prepares a packet and scores a complete independent return. No human return is included. The seed is 20261216 with Python 3.12. Execute the preparation command once and give the reader only the resulting ZIP with its [instructions](reviewer-guide.md). The draw covers all nine occupied edit scope by endpoint cells in the 81 additions. One slot per cell precedes the allocation of 18 remaining slots by the largest remainders of residual cell counts. The packet includes the 27 probability cases, all nine reports with B, D and H, all nine kernel studies with integrated measurements and four boundary cases (R061, R092, R088, S0310). After deduplication, 16 reports enter only through targeted selection. The expanded packet adds R051, S0255, S0460 and S0501 without changing the probability draw. Use the packet and scoring script from the same revision because the case codes are shuffled. The packet masks labels and selection reasons. The papers themselves retain their authors and affiliations.

~~~sh
python manual_review.py --prepare reader.zip
~~~

When the reader returns a completed ratings.csv, retain the original and run the scoring command in a fresh output directory. Only the 27 probability cases contribute to the weighted estimates. The full paired.csv includes the other cases for discrepancy review. A targeted case already in the draw retains its sampling weight. An undefined kappa is marked explicitly. Treat the initial file as evidence before adjudication. A complete form alone cannot prove that a human read each paper.

~~~sh
python manual_review.py --score ratings.csv --out adjudication
~~~

## Drawings

The [eight-page draw.io document](figures.drawio) and [gallery](exports/plates.pdf) follow article order. The chronological poster and the compact numerical index are separate lookup aids. The workflow drawing retains its source specification and icon license. The figures follow [qhy991/Scientific-Figure-Design](https://github.com/qhy991/Scientific-Figure-Design/tree/d88f87dad2952af3ee450873c67e95be5ae44e71) and share the [paper palette](data/palette.json).

### Figure 1

The [relationship ledger](data/lineage.tsv) records the earlier and later study keys, relation type, PDF page locations in the later study and the basis for each link. The analysis script joins these keys to the matrix to generate [the table in Appendix C](results/lineage.tex). Only directed links need a ledger entry. The native drawing stores paper keys in the report property of each linked title and uses these keys as the endpoints of each directed connector. Edit the [single drawing](drawio/lineage.drawio) before assembling the gallery. The drawing [specification](drawio/lineage.yaml) records the visual conventions and rendering checks.

The [affiliation table](data/affiliations.tsv) supplies the italic labels and the expanded names in Appendix D. Page 1 of the version identified in the matrix is the source for each author block. Vertical bars separate institutions within each field. Additional affiliations printed in a footnote are recorded separately. Team names appear as credited. The diagram uses one institution label per paper, irrespective of the number of authors. An affiliation does not create a technical link.

The design draws on the branching map in [Zou et al., Fig. 2](https://arxiv.org/pdf/1905.05055#page=2) and the milestone annotations in [Han et al., Fig. 1](https://arxiv.org/pdf/2012.12556#page=2). Each branch orders its own examples. Horizontal distance has no common time scale. Each directed edge encodes one documented relation. Other predecessors can appear in the evidence column. The article includes a static vector copy. Use the standalone PDF to open a paper by clicking its title.

### Regeneration

After updating the data and running analyze.py, use the following commands with draw.io Desktop. Omit --charts to preserve manual changes in individual drawing files. The flag regenerates charts and both numerical indexes. It refreshes the affiliations and paper links in lineage.drawio while preserving its layout. The workflow drawing remains unchanged. Re-export the large sheet directly to preserve clickable PDF annotations.

```sh
python -m pip install pypdf
D="/Applications/draw.io.app/Contents/MacOS/draw.io"
python figures.py --charts --drawio "$D"
"$D" -x -f pdf --crop --border 0 -o exports/panorama.pdf drawio/panorama.drawio
"$D" -x -f pdf --all-pages --crop --border 0 -o exports/plates.pdf figures.drawio
```

## Numeric inputs

| File | Primary source and unit |
| --- | --- |
| [comparators.csv](data/comparators.csv) | ICML KernelBench Table 1 and R064 Table 2, R066 Table 1, R067 Tables 1–2 and R078 Table 1. Values are percentages for Levels 1–3. Each change is compiled minus eager within a row and a level. All 36 rows with both references in the five main comparisons are retained. Only order statistics are summarized across studies. |
| [feedback.csv](data/feedback.csv) | [ICML KernelBench Table 2](https://proceedings.mlr.press/v267/ouyang25a.html). Nine model-by-level cells. Blank independent-sampling entries for R1 are unavailable. |
| [protocol.csv](data/protocol.csv) | R128 Figure 1 and Table 1, Level 2, GPT-5.5 medium, H200. Each successive percentage change uses the preceding rounded value. |
| [contrasts.csv](data/contrasts.csv) | Selected reports with local source and table references. R062 and R094 use distinct denominators and are excluded from numeric subtraction. The two R129 rows refer only to the Figure 3 trajectory. |
| [sglang.csv](data/sglang.csv) | [Kernel-Smith v2 Table 4](https://arxiv.org/html/2603.28342v2#S6.T4) and [SGLang PR 20778](https://github.com/sgl-project/sglang/pull/20778). The same 24 pairs appear in both. Input/output lengths are tokens, latency is milliseconds. The separate 4.78× local result is in [Table 3(a)](https://arxiv.org/html/2603.28342v2#S6.T3.st1). |
| [ultrafast.csv](data/ultrafast.csv) | Pinned public board, one starter, 16 primary agent records, seven effort variants and four extended checkpoints. Only the 23 eight-hour records enter the reconstruction. Cost means API-equivalent USD, outTok millions of output tokens, steps model calls, abJobs A/B jobs, variants measured candidates and checks full self-checks. Blanks preserve unavailable values. |

For Ultrafast-Bench, consult the [task](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/tasks/dpsk-v41f-single-stream-decode/instruction.md), [correctness gates](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/starter/runtime/TESTS.md), [evaluator](https://github.com/ultrafast-bench/ultrafast-bench/blob/386cc8265c97b4a910caaf94bc313f7ede6aea7a/tasks/dpsk-v41f-single-stream-decode/tests/score.py), [timing arrays](https://github.com/ultrafast-bench/ultrafast-bench.github.io/blob/511f554bcdcb42274adba58ce7b62ebe54c25564/assets/js/data.js), [display logic](https://github.com/ultrafast-bench/ultrafast-bench.github.io/blob/511f554bcdcb42274adba58ce7b62ebe54c25564/assets/js/main.js) and [waiver notes](https://github.com/ultrafast-bench/ultrafast-bench.github.io/blob/511f554bcdcb42274adba58ce7b62ebe54c25564/index.html#L121). Hidden grades, per-run uncertainty and actual per-candidate accepted-token counts cannot be recovered from the table. The weighted comparison changes the weighting of log speed ratios. It does not change the published leaderboard.

## Reanalysis outputs

* [Selection loss](results/leaders.csv) uses the same published rates as Section 7.3. Within a study and level, subtract the compiled rate of each eager winner from the best compiled rate. The last two columns give the minimum and maximum across tied choices in percentage points. Ten panels have zero loss, four have positive loss for every choice and one depends on the tie. [Table 8](results/selection.tex) lists every panel with a positive maximum. The rates measure success against a reference. They do not measure latency.

* [Comparator pairs](results/ordering.csv) record 375 unordered comparisons on 15 panels. Gaps are first minus second within each reference. A margin is strict on both sides. The same-scale column uses a coarse common selection label, without assuming equal hardware budgets. [Sensitivity](results/sensitivity.csv) and [leaders](results/leaders.csv) separate stable orders, unresolved ties and swaps among leaders. [Bounds](results/bounds.csv) reports feasible counts for the intersection and exclusive wins.
* [Scope mix](results/scope_mix.csv) records counts before standardization. [Endpoints](results/endpoints.csv) crosses edit authority with the broadest timer. [Summary](results/summary.json) includes study-weighted, leave-one-out and scale-restricted counts.
* [Context mixtures](results/context_mixture.csv) contain all 120 primary and 120 display comparisons. Each log column favors the first entry when positive. The minimum total variation is a fraction of probability mass. The last four columns give one tie-achieving mixture. Empty cells mean no feasible tie. [Crossovers](results/crossovers.csv) constrains weights to be equal within each pair of short and long tiers. [Perturbation radii](results/perturbation.csv) are percentages of candidate time and are not empirical error estimates.

## Optional verification against source revisions

[verify_snapshots.py](verify_snapshots.py) in local mode uses read-only Git operations on three existing clones that contain the pinned commits. It independently enumerates the README title placements, checks them against the CSV and matches the public starter and timing rows to the two upstream code repositories. The script requires Git, Python 3.10 or later and json5 (tested with 0.17.3). From the survey directory, use this repository as the first path. The example assumes sibling clones of the two Ultrafast-Bench repositories. The three paths correspond to [the collection](https://github.com/qhy991/Awesome-LLM-Kernel-Agent), [the task](https://github.com/ultrafast-bench/ultrafast-bench) and [the site](https://github.com/ultrafast-bench/ultrafast-bench.github.io), in that order.

```sh
python -m pip install json5
python verify_snapshots.py .. ../../ultrafast-bench ../../ultrafast-bench.github.io
```
