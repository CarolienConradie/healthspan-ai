# Facts to update in the portfolio repos

Every value below was read from a committed artifact on
`levelup/healthspan-ai` on 2026-10-02. Nothing here is estimated.

Two files to change:

- `~/Documents/vibe-projects/developer-portfolio/src/data/projects.ts` (slug `healthspan-ai`)
- `~/Documents/vibe-projects/project-directory/src/data/projects.ts` (slug `healthspan-ai`)

---

## 1. Numbers that are now wrong

| Where | Says | Should say |
|---|---|---|
| developer-portfolio · `impact[2]` | trouble sleeping **OR 3.44** (women) | **3.46** — the committed `adjusted_model_female.csv` says 3.4551, and `test_docs_truth.py` already pins the README to 3.46 |
| developer-portfolio · `caseStudy` "What the weighted data actually says" | OR **3.44** / 5.34 | **3.46** / 5.34 |
| developer-portfolio · `stack` → Testing | pytest "45% floor", Vitest "**34** frontend tests" | **256 backend tests across 26 files**, coverage **53%** (floor still 45%), **71 frontend tests across 6 files** |
| project-directory · `testing[0]` | "pytest — **148 tests** across 20 files" | "pytest — **256 tests** across 26 files" |
| project-directory · `testing[1]` | "currently **46.9%**" | "currently **53%**" |
| project-directory · `testing[3]` | "Vitest — **34 tests** across 3 frontend files" | "Vitest — **71 tests** across 6 frontend files" |
| project-directory · `languages` | "Python **3.11+**" | "Python **3.12**" (CI pins 3.12; `.nvmrc` pins Node 22) |

## 2. The retraction — must be changed, not just added

The old fairness claim is **wrong** and appears in both repos. Measured by
calibration-in-the-large (which, unlike Brier, does not move with prevalence),
women's O/E runs 0.98–1.12 across income with no trend.

**developer-portfolio · `caseStudy` "Explainability, calibration, and honest reporting"** currently says:

> "calibration is systematically worse for lower-income and less-educated
> respondents (Brier 0.10–0.13 below the poverty line vs 0.02–0.04 at PIR ≥ 4.0)"

Replace with:

> "The fairness section is genuinely uncomfortable, and the discomfort moved
> once I measured it properly. Ranking subgroups by Brier said calibration was
> worst for the poorest — but Brier is bounded by the base rate, so that
> ranking largely recovered the prevalence ordering. Calibration-in-the-large is
> flat across income for women (O/E 0.98–1.12). The real disparity was somewhere
> I had not looked: the model ships a screening cut-off, and at that cut-off it
> detects 92% of cases among women below the poverty line and 45% among women
> above four times it (intervals [0.86–0.96] and [0.27–0.68], non-overlapping).
> I retracted the original finding in the model card, the ethics document and
> the UI, with a test that fails if it reappears."

**developer-portfolio · `hard`** currently ends "…and the calibration gap for
lower-income subgroups is a finding you have to keep in the headline." Replace
that clause with: "…and the fairness finding I had published turned out to be
mostly a property of the metric, which was a worse problem than the finding."

## 3. The "What's next" section is now done

**developer-portfolio · `caseStudy` "What's next"** promises two things that
have since been built. Replace the first two sentences:

> "The 2021–2023 cycle is already carried as a dataset-only reference surface…
> Next is deciding whether those items are usable enough to extend training, and
> tackling the calibration gap for lower-income subgroups…"

with:

> "Both of the things I had listed as next are done, and neither ended where I
> expected. The 2021–2023 items are not usable enough to extend training — ten
> features including the strongest predictor simply do not exist in that cycle —
> but testing transport anyway was worth it: scoring the same reduced model on
> both periods separates the 0.053 AUC cost of the missing questionnaire from
> the 0.043 attributable to the period, and that 0.043 does not survive its own
> interval, so I claim no change in discrimination. Prevalence, though, rose from
> 8.4% to 12.2%. And the calibration gap turned out to be largely a Brier
> artifact; the real disparity is in who the shipped threshold detects."

## 4. New material worth adding

**developer-portfolio · `impact`** — consider replacing the third bullet (or
adding a fourth) with the single most memorable fact:

> "At the deployed screening cut-off the model detects 92% of cases among women
> below the poverty line and 45% among women above 4× it — a disparity that
> threshold-free fairness metrics could not see"

**developer-portfolio · `stack`** — add to `Data & ML`:

- `Rao–Wu rescaled bootstrap — design-based replicate weights (200 replicates)`

and to `Hosting`:

- `Frontend deployable standalone — the served model exports to 19 KB of JSON per sex and scores in-browser`

**developer-portfolio · `tech`** — no change needed; it is accurate.

**project-directory · `buildTools`** — add `make` (the pipeline is now a DAG of
file targets, `make -n all` prints it).

**project-directory · `backend`** — add:

- `{ name: "Rao–Wu replicate bootstrap", note: "design-based intervals on every prediction" }`

**project-directory · `frontend`** — update the Vitest note and add:

- `{ name: "In-browser model scoring", note: "19 KB JSON per sex; parity with scikit-learn tested to 1.1e-16" }`

**Both** — the `description` can gain one clause: "…fairness measured at the
deployed threshold rather than only threshold-free, and design-based prediction
intervals from replicate weights."

## 5. Two new case-study sections worth writing (developer-portfolio)

Suggested, with the numbers to use:

**"Measuring the model you actually ship"** — the fairness retraction. The point
a reviewer remembers: the project published a fairness finding, then found the
metric was the problem, and corrected it in public with a regression test. Cite
O/E 0.98–1.12 vs Brier 0.132 → 0.041, and sensitivity 0.92 → 0.45.

**"Two ways of being uncertain"** — Rao–Wu vs Taylor agreeing to 5.3% (SE 0.2238
vs 0.2120), the design effect of 2.6 decomposing into 1.86 weighting × 1.25
clustering, and the same machinery putting an interval on every served
prediction. Worth including the mistake: the first version used a percentile
interval over the replicates, which put the served estimate at the 62nd
percentile of its own spread and sometimes outside its own bounds; the fix was
to use the Rao–Wu estimator as specified, about the full-sample estimate.

## 6. Still true — do not change

- 43,412 adults, 37,191 with a complete PHQ-9, seven cycles 2005–March 2020
- the 5,569-respondent overlap trap and the 15.2-year denominator
- weighted prevalence 7.8% (CI 7.34–8.23), women 9.8% vs men 5.7%
- sex models ROC-AUC 0.808 women / 0.805 men, Brier 0.077 / 0.044
- both sexes select sigmoid calibration
- "Deploy-ready, not hosted" — still accurate; nothing has been deployed
