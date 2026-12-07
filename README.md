# Predicting Methanol Productivity of CO₂-Hydrogenation Catalysts with Machine Learning

**[▶ Live Streamlit app](**  https://co2-methanol-catalyst-project-4zrsprs4uq63nyu23fsvxo.streamlit.app/)**

## Executive summary

**Business problem.** A catalyst is the "machine" inside a chemical reactor. It sets how much product a plant gets per hour and per dollar. New catalyst recipes are found by making and testing each one, which is slow and expensive. In this high-throughput CO₂-to-methanol campaign it took **six generations and 143 catalysts**. Judging candidates by CO₂ conversion is misleading. At the same 6–9% conversion, the methanol rate varied from **0.001 to 0.142 mol/(h·g metal)**.

**Research** Can machine learning predict methanol production in a fixed-bed CO₂-hydrogenation reactor from catalyst composition and operating temperature, *for catalysts it has never seen*? Can those predictions identify more productive and cost-effective formulations?

**Solution.**
- A reproducible pipeline that predicts the **target variable y = `MeOH Formation Rate [mol/(h*gMetal)]`** from 31 features known before a run starts: recipe, molar ratios, dispensing, and temperature.
- **Validation:** whole catalysts are held out, so no catalyst appears in both training and test.
- **Model choice:** an optimized (tuned) Random Forest, compared against naive baselines with a statistical test.
- **Decisions:** model results are converted into cost-per-output terms.

## Results: optimized model vs naive baseline (29 unseen catalysts, 108 runs)

| Metric | Naive baseline (mean rate at that temperature) | **Optimized model** (tuned Random Forest) |
|---|---|---|
| RMSE, mol/(h·g metal) | 0.0385 | **0.0141** (−63%, 95% CI −49% to −77%) |
| MAE, mol/(h·g metal) | 0.0325 | **0.0093** |
| R² | 0.09 | **0.88** (5-fold grouped CV: 0.87 ± 0.04) |
| Catalysts predicted better | | **27 of 29** |
| Wilcoxon signed-rank, one-sided (per catalyst) | | **p = 3 × 10⁻⁷** |
| Flagging top-20% runs: precision / recall | 0% / 0% (flags none) | **83% / 88%** |

Leave-one-generation-out stress test: the model beats the baseline on all 6 unseen design generations. On the new In-rich family (`2_NoCost`) the margin is narrow (RMSE 0.032 vs 0.035), so it interpolates within known chemistry rather than discovering new chemistry.

## Business justification

| Model result | What it means operationally |
|---|---|
| Precision 83% for "top-20% performer" | Finding one top catalyst takes about **1.2 syntheses** when following the model, versus **6.4** when picking at random (16% base rate). That is **about 5× fewer experiments** per winner. |
| MAE ±0.009 mol/(h·g metal) | Roughly a tenth of a good Cu catalyst's rate (0.08–0.15). That is precise enough to rank candidates, not to replace confirmation runs. |
| What-if: 250 → 275 °C | **+57%** methanol per kg of catalyst at no catalyst cost. The energy cost of heating is not modelled. |
| What-if: +0.5 wt% Zn | **+9%** per kg and **+9% per $** (+$5/kg). The best recipe lever. |
| What-if: +0.5 wt% Cu | +7% per kg but −3% per $ (+$22/kg). Pays only if catalyst cost is minor. |
| What-if: +0.5 wt% In | +2% per kg but **−82% per $** (+$778/kg). Avoid. |
| What-if: +0.2 wt% K | **−60%** output. K acts as a methanol poison in this data. |
| Cost vs performance | Cu-rich catalysts (median $156/kg) deliver about **58× more methanol per $** than In-rich ones (median $5,705/kg). The Pareto front is lean Cu–Zn/ZrO₂ from Generations 4–5. |

The what-if values come from the optimized model applied to 94 real Cu-rich ZrO₂ runs. Each run has one input changed, every derived feature is rebuilt, and changes stay within training ranges. They are model associations, not causal proof. Ridge coefficients are provided as a linear cross-check in `reports/tables/ridge_coefficients.csv`.
