<div align="center">

# Consistent Is Not Correct

### Auditing Large Language Model Synthetic Users for Text-Based A/B Testing

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/Code%20license-MIT-2E7D32)](LICENSE)
[![LLM calls](https://img.shields.io/badge/LLM%20calls-32%2C028-455A64)](data/README.md)
[![Participants](https://img.shields.io/badge/Survey%20participants-80-6A4C93)](data/README.md#human_selection_ratescsv)
[![API key](https://img.shields.io/badge/API%20key-not%20needed%20to%20reproduce-D9661F)](#reproduce-the-results)

[Key findings](#key-findings) ·
[Reproduce](#reproduce-the-results) ·
[Repository structure](#repository-structure) ·
[Data](data/README.md) ·
[Citation](#citation)

</div>

Product teams increasingly ask large language models (LLMs) to act as synthetic users and choose between two designs before running a live A/B test. Results that stay stable across prompts and models are often trusted. **This study tests whether stability actually signals agreement with people.**

Four LLMs, prompted with fictional shopper personas, made 32,028 choices in 23 design scenarios. We varied the scenario description, option order, persona detail and model, and compared the choices with a survey of 80 people on the same scenarios.

This repository contains the data, prompts and code behind the paper. Every reported result can be recomputed offline.

<p align="center">
  <img src="figures/Figure_1_design.png" alt="Study design. Scenarios, personas and option orders form prompts for four LLMs. Their choices give a consistency score and a selection rate, which are compared with a survey of 80 people." width="880">
</p>

## Key findings

| Question | Result |
|:--|:--|
| **Do LLMs and people favor the same design?** | Usually. Majorities matched in **19 of 23** scenarios; *r* = 0.79, 95% CI [0.56, 0.91]. |
| **Are the percentages accurate?** | No. The mean absolute error was **14.1 points**, against 16.2 for always predicting 50%. LLM preferences were about twice as strong as human ones. |
| **Does the wording of a scenario matter?** | Yes. Rewriting the description moved selection rates by **4.8 to 38.3 points** in the five scenarios tested. |
| **Does option order matter?** | Yes. Reversing the order moved selection rates by **up to 32.5 points**. |
| **Does agreement among models signal agreement with people?** | Not here. Demographic personas had the highest four-model consensus (73.6%) and the largest error (20.2 points). |
| **Does a composite stability score do better?** | We found no evidence that it does. The two largest errors were in scenarios rated *High*. |

<p align="center">
  <img src="figures/Figure_5_llm_human.png" alt="Scatter plot of LLM against human selection rates for 23 scenarios. Most points fall in the shaded areas where both majorities agree, but LLM rates are more extreme." width="470">
</p>
<p align="center"><sub>LLM and human selection rates in the 23 base scenarios. Shaded areas mark the same majority; the dotted line marks equal rates.</sub></p>

> **In practice:** synthetic users can suggest which design people may favor. Do not read their percentages as forecasts, and do not treat stable answers as validated ones.

## Reproduce the results

No API key is needed, and no model is called.

```bash
git clone https://github.com/Dawn2310/llm-synthetic-user-audit.git
cd llm-synthetic-user-audit
pip install -r requirements.txt

python analysis/verify.py
```

`verify.py` recomputes every table and figure in a temporary folder and compares the tables with the released ones. It takes about a minute and should end with:

```text
PASS: 38 result files reproduced
      same majority 19/23, r = 0.79, MAE = 14.1 points (always predicting 50%: 16.2)
```

To regenerate the files in `results/` and `figures/`, run the scripts in this order:

| Script | Produces | Paper |
|:--|:--|:--|
| `analysis/main_analysis.py` | Selection rates, sensitivity to description, order, repetition and persona, and stability scores | RQ1, RQ3 |
| `analysis/human_comparison.py` | Direct comparison with people, and bounds for removing any one participant | RQ2, RQ3 |
| `analysis/order_matched_check.py` | Comparison using only the option order that participants saw | Robustness |
| `analysis/surs_common_components.py` | Stability score limited to the four components that all scenarios share | Robustness |
| `analysis/make_figures.py` | Figures 2–7, S1 and S2 | Figures |

<details>
<summary><b>Collecting new model responses</b></summary>

<br>

This step calls paid APIs and is **not** needed to reproduce the paper. Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `TOGETHER_API_KEY` and `DEEPSEEK_API_KEY`, then run:

```bash
python collection/pipeline.py --phase pilot   # one scenario and one persona, as a test
python collection/pipeline.py --phase full    # 23 base scenarios, runs 1-3
python collection/pipeline.py --phase exp4    # 10 rewritten descriptions, runs 1-3
python collection/pipeline.py --phase exp5    # 5 scenarios, runs 4-9
```

Responses are saved to `data/experiment.db`, which Git ignores. New responses will differ from the released ones because sampling is random and providers update their models.

</details>

## Study design

| Factor | Levels |
|:--|:--|
| **Scenarios** | 23 base scenarios on interface, copy and recommendation design, plus 10 rewritten descriptions (concise and expanded versions of 5 scenarios) |
| **Personas** | 20 fictional identities, each at 3 depths: demographic, biographical and interview |
| **Models** | GPT-4o · Claude Sonnet 4.6 · Llama 3.3 70B Instruct Turbo · DeepSeek-V4-Flash |
| **Option order** | Original and swapped |
| **Settings** | Temperature 0.7; collected 22–29 May 2026 |
| **Primary data** | 15,840 balanced calls: 480 for each of the 33 scenario IDs |
| **Human reference** | 80 survey participants, who answered all 23 base scenarios without a persona |

**SURS**, the stability score examined in the paper, averages up to five components from 0 to 1: consistency across option order, description, repetition, model and persona. A higher score means more consistent choices. It does not mean closer agreement with people.

## Repository structure

```text
llm-synthetic-user-audit/
├── data/          Call-level LLM responses and human selection rates
├── scenarios/     23 base scenarios and 10 rewritten descriptions
├── personas/      20 identities at three depths
├── prompts/       System and user prompt templates
├── survey/        Survey page and the option order shown to participants
├── collection/    Scripts that queried the four models
├── analysis/      Analysis, figure and verification scripts
├── results/       Generated tables
└── figures/       Paper figures (PDF and PNG)
```

Column definitions and known data issues are in the [data guide](data/README.md).

## Limitations

- The 23 scenarios were chosen purposively, and the 80 participants are a convenience sample. The results should not be generalized to other products or populations.
- The survey is a human reference, not a ground truth about which design is better. No live A/B test was run.
- Scenarios were described in text. Models and participants did not see rendered interfaces.
- With 23 scenarios, the analysis of the stability score is exploratory. Limiting it to four common components changed the correlation with error from 0.21 to 0.50, an estimate that depended strongly on one scenario.

## Citation

If you use this repository, please cite:

```bibtex
@unpublished{nguyen2026consistent,
  title  = {Consistent Is Not Correct: Auditing Large Language Model Synthetic Users for Text-Based {A/B} Testing},
  author = {Nguyen, Luong Hai Dang},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/Dawn2310/llm-synthetic-user-audit}
}
```

## License

Code is released under the [MIT License](LICENSE). Data, prompts and model outputs are shared for research and reproducibility; model outputs may also be subject to the terms of their providers.

## Contact

**Nguyen Luong Hai Dang**, Faculty of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam · [ORCID](https://orcid.org/0009-0004-6155-5437)

For questions or problems, please [open an issue](https://github.com/Dawn2310/llm-synthetic-user-audit/issues).
