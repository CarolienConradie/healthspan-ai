# The 60-second demo

One minute, four beats. The through-line is that this project measures the thing
it ships and says so when the answer is "we can't tell".

Setup, once, before anyone is watching:

```bash
make all                                          # or: the artifacts are already built
python -m uvicorn app.backend.main:app --port 8001 &
cd app/frontend && npm run dev                    # http://localhost:5176
```

---

## 0:00–0:15 · The thing it ships, with its uncertainty

Open **What-if**. Pick *Short sleeper under strain*, hit **Run the model**.

> "It returns 50.8% — and a range, 35.2 to 66.3. That's not an error bar on the
> person, it's design-based: how much the estimate moves if the survey had
> sampled different communities. It comes from refitting the model on 200
> Rao–Wu replicate samples of the survey's own sampling units. Note how wide it
> is out here — the model is least sure exactly where it is most alarming."

Then, the hook: **stop the API** (Ctrl-C) and run the model again.

> "Still instant. The model is 19 KB of JSON in the browser, and it agrees with
> scikit-learn to 1.1e-16 across 460 test profiles. The page says exactly what
> it lost — the explanation and the interval — rather than pretending."

## 0:15–0:35 · The uncomfortable finding

Go to **Fairness**. The income panel is the whole beat.

> "Everyone publishes ROC-AUC by subgroup. But this ships a *threshold*, and at
> that threshold the model catches 92% of cases among women below the poverty
> line and 45% among women above four times it. The intervals don't overlap, so
> it's real.
>
> The Brier column next to it falls smoothly with income — which is what the
> earlier version of this project published as a calibration gap. It isn't one.
> Brier is bounded by the base rate, so it mostly recovers prevalence.
> Calibration-in-the-large is flat: O/E 0.98 to 1.12. I retracted that finding
> in the model card, the ethics doc and this page."

If they ask "so fix it": no single cut-off can. Equalising sensitivity needs
unequal cut-offs, which raises flag rate and lowers precision exactly where
detection is worst. That trade-off is stated, not resolved quietly.

## 0:35–0:50 · The result that refuses to be a headline

```bash
healthspan-transport
```

> "The 2021–23 cycle redesigned its sleep and activity questionnaires, so ten
> features — including the strongest predictor — don't exist. Score naively and
> you get a 0.097 AUC drop, which looks like post-pandemic degradation.
>
> Score the *same reduced model* on both periods and it splits: 0.053 is the
> missing questionnaire, 0.043 is the period. And that 0.043 has an interval of
> [0.000, 0.088] — a lower bound of 0.00001 — and a defensible alternative
> crosswalk moves it to [−0.010, 0.077]. So I don't claim it. What did move is
> prevalence: 8.4% to 12.2%."

## 0:50–1:00 · Why you can believe any of it

```bash
make -n all        # the pipeline as a DAG, not fifteen commands in README order
```

> "Two independent variance estimators agree to 5.3%. Every number in the README
> is checked against its artifact by a test, so the prose can't drift from the
> pipeline. 322 tests. And the fairness figure has a pixel test, because the
> caption promised hollow markers and the plot was drawing them underneath."

---

## If they have five minutes instead

- `reports/model_cards/model_cards.md` — the fairness and transport sections.
- `src/models/replicates.py` — why `m_h = n_h - 1` (negative weights otherwise).
- `src/models/intervals.py:interval_for` — the first version was a percentile
  interval and put the served estimate outside its own bounds.
- `tests/test_calibration_metrics.py::test_brier_tracks_prevalence_where_oe_does_not`
  — the finding, as an executable test.
- `app/frontend/src/lib/score.parity.test.ts` — the 1.1e-16 claim.

## Questions worth being ready for

**"Why logistic regression?"** Three models land within 0.002 ROC-AUC and no
pair is distinguishable by DeLong. The threshold matters far more than the model
— at 0.5 these recover ~8% of cases. So the interpretable one ships.

**"Isn't 0.81 AUC weak?"** For self-reported cross-sectional survey data, yes,
and the Optuna search moving CV AUC by ≤0.007 is the evidence that it's the data
and not the capacity. The honest deployment number is the temporal one, 0.79.

**"Is the browser model a security risk?"** It's a published linear model on
public data — the coefficients are in the model card already. No user input
leaves the browser on that path.
