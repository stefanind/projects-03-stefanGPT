# Hotel Booking Cancellation and Retention Analytics Project

## Summary
My `hotel-booking-cancellation` project predicts cancellation risk and uses it to prioritize a hypothetical hotel retention team's limited outreach capacity. I connect model evaluation to a practical decision: which bookings should receive up to 150 calls per week, and what assumptions would make the program worthwhile? I compare models, simulate a standing outreach queue, and separate retrospective targeting quality from uncertain intervention economics. My analysis does not show that calls actually prevented cancellations.

## Key Facts
- Repository: https://github.com/stefanind/hotel-booking-cancellation
- Project type: Applied data science / cancellation prediction / operational policy evaluation
- Data: 119,390 bookings and 32 columns from city and resort hotels, with arrivals from July 2015 through August 2017
- Original data publication: Antonio, de Almeida, and Nunes (2019), Hotel booking demand datasets
- Target: Cancellations and no-shows, represented by `is_canceled`
- Selected model: L2-regularized logistic regression with C = 1
- Selected policy: Cancellation-risk score multiplied by booked room value
- Final evaluation: A separate 13-week historical holdout, with 150 call slots per week

## My Implementation and Analysis Work
- I built reusable data preparation, model definitions, queue simulation, and financial-scenario functions.
- I compared logistic regression and CatBoost under the same population, features, and weekly capacity constraint.
- I separated model selection, outreach ranking, and financial assumptions rather than treating a model score as a business result.
- I organized six notebooks from preparation through final evaluation, with saved outputs and shared Python modules.
- I documented methodological choices, limitations, an executive summary, and a technical report. My report discloses support from AI coding assistants for implementation and review of methodological assumptions.

## Data Preparation and Leakage Controls
I retain the original CSV and prepare an in-memory copy. I validate the cancellation target against both canceled and no-show statuses, normalize categorical whitespace, preserve missingness information for children, and use explicit missing-category labels. I treat agent and company codes as categorical identifiers.

I flag and retain exact-match rows because the anonymized data lacks a reservation ID: matching records may represent separate bookings. I also flag questionable ADR, zero-night, and zero-guest records rather than applying unsupported repairs. My 27 candidate features exclude known outcome or post-booking fields, including final status and status date, assigned room type, booking changes, and waiting-list duration. The source still lacks verified booking-time feature snapshots, so these exclusions do not eliminate every possible timing problem.

## Chronological Evaluation Design
I reconstruct a booking-date proxy as arrival date minus lead time. My modeling population includes complete booking cohorts with lead times of 0 to 180 days: 76,863 rows across 86 complete weeks. I use 60 training weeks, 13 validation weeks, and 13 holdout weeks.

To avoid fitting on unresolved future outcomes, I restrict fitting to training-period bookings whose arrivals precede validation, leaving 43,264 resolved training rows. I select the model and calling policy on validation and freeze the specification before holdout. This remains a retrospective cohort experiment: some validation outcomes resolve after holdout bookings were made, so I do not present it as a fully prospective model-selection replay.

## Why I Selected Logistic Regression
I compare logistic regression with C values 0.1, 1, and 10, and CatBoost with depths 4, 6, and 8. Logistic regression uses standardized numeric features and one-hot categorical encoding. CatBoost uses categorical inputs directly, 500 iterations, a 0.05 learning rate, and a fixed seed.

On validation, logistic regression with C = 1 reaches 1,132 cancellation outcomes in 1,950 calls, with mean weekly precision@150 of 58.05%. CatBoost at depth 6 reaches 1,137, or 58.31%. I select the simpler logistic model because the operational difference is only five outcomes. Average precision and Brier score are supporting diagnostics; I choose models around the weekly queue constraint rather than ROC AUC alone.

## How My Weekly Calling Policy Works
My simulated queue makes bookings eligible on the Monday after their reconstructed booking week. I allow at most 150 outreach attempts each Monday and one call per booking; uncalled eligible bookings carry forward. Arrived, previously called, and already-canceled bookings leave the actionable queue. Same-day cancellations remain eligible because dates do not establish within-day event ordering. Validation and holdout each start with an empty queue.

I compare risk alone, risk times booked value, and an additional arrival-proximity boost. I select `risk * max(adr, 0) * total_nights`; the urgency variant does not justify its added complexity on validation. Scores remain fixed from booking time. My priority score is a ranking index, not a calibrated expected-dollar-loss estimate. Actual cancellation timing is used only for evaluation loss, never to rank a call list.

## My Recorded Holdout Results
For the selected risk-times-value policy, my saved 13-week holdout analysis records:
- 1,950 simulated outreach slots.
- 1,146 selected bookings that later canceled or became no-shows: 1,118 cancellations and 28 no-shows.
- Mean weekly precision@150 of 58.77%, approximately 58.8%, versus 25.99%, approximately 26.0%, for a capacity-matched random queue averaged over 100 seeded simulations.
- 803,697 ADR-equivalent units of canceled booked room value reached, 15.9% more than risk-only ranking.

Value weighting reaches fewer cancellation outcomes than risk-only ranking, which reaches 1,278, while reaching greater booked value. These are historical targeting results, not successful guest contacts, saved bookings, recovered revenue, or observed profit.

## Financial Scenarios and Business Interpretation
I model a hypothetical $50 property-credit offer, a $5 staff cost per attempted call, 70% contribution margin, assumed save rates of 5%, 10%, or 20%, and effective credit costs of $25 or $50 per attempt. I compare linear room-resale recovery within 30 days against no resale. The data does not measure these inputs, and ADR currency is undocumented; dollar scenarios assume matching dollar-equivalent units.

At a $25 effective credit cost, quarterly cost is $58,500. Under linear resale recovery, assumed 10% and 20% save rates yield net returns of -$49,375 and -$40,251, with a 64.1% break-even save rate. Under no resale, the corresponding returns are -$2,241 and $54,018, with break-even at 10.4%. I present these as sensitivity scenarios, not forecasts or realized savings.

## Operational Gaps and Next Steps
My weekly schedule misses 3,207 holdout bookings that cancel before their first possible Monday. It ends with 5,621 active, uncalled bookings. I therefore report queue timing and backlog alongside precision, rather than assuming the schedule reaches every booking that matters.

Before operational use, I would need genuine booking-time snapshots, reservation identifiers, current economics, contact records, and room-resale recovery by cancellation notice. A randomized pilot is needed to estimate incremental stay completion and whether benefits exceed staff and credit costs. My historical data covers only two hotels and does not measure contactability or causal outreach effectiveness.

## Technologies and Reproducibility
Python, pandas, NumPy, scikit-learn, logistic regression, CatBoost, Jupyter, and reusable model/evaluation pipelines. My six notebooks reconstruct their required data and models from the source CSV and include saved outputs. Shared code lives in `modeling/prepare_data.py`, `modeling/models.py`, and `modeling/evaluation_policy.py`. Fixed settings, chronological periods, and seeds support repeatability; changing queue capacity or economic inputs requires rerunning the analysis.

## Answer Boundaries
I describe this as a retrospective data science and policy-evaluation project. I do not claim that I deployed a retention service, contacted actual guests, prevented cancellations, proved causal uplift, achieved realized savings, or established a profitable program. I distinguish predictive performance from operational policy performance and financial assumptions. I retain the source's currency, feature-timing, population, and outcome-delay limitations when discussing results.

## Source Snapshot
Reviewed on November 2, 2026, against [the repository snapshot](https://github.com/stefanind/hotel-booking-cancellation/tree/181b07030979509ae8c09f1d2ca1cb1e07f424a6), commit `181b07030979509ae8c09f1d2ca1cb1e07f424a6`. Primary evidence includes `README.md`, `docs/executive_summary.md`, `docs/technical_report.md`, shared preparation/model/evaluation code, and the saved final-evaluation notebook. Results above come from the committed analysis; no model fitting, outreach experiment, or financial evaluation was newly run while preparing this entry.
