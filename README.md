<div align="center">

# MTPLP - Motor TPL Pricing, GLM vs LightGBM Tariffs & Adverse Selection
### French Motor Third-Party Liability (freMTPL2): Claim Reconciliation, Risk-Profile Grouped Validation, Frequency x Severity vs Tweedie, Lorenz / Double Lift & a Two-Insurer Market

<br/>

![Data](https://img.shields.io/badge/Data-freMTPL2%20678k%20Policies-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Poisson%20%2F%20Gamma%20GLM%20%2B%20LightGBM-0F766E?style=flat-square)
![Gini](https://img.shields.io/badge/Gini-0.296%20%E2%86%92%200.328-0F766E?style=flat-square)
![Adverse Selection](https://img.shields.io/badge/GLM%20Insurer%20Loss%20Ratio-137.8%25-B91C1C?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**A motor-insurance pricing system on 668,896 reconciled French policies that asks the question a pricing actuary actually faces: a gradient-boosted tariff ranks risks only slightly better than the classic GLM, so does the difference matter? It does, as soon as a competitor uses it.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>668,896</h2><sub>policies after reconciliation (26,404 claims)</sub></td>
<td align="center"><h2>37.9%</h2><sub>policies sharing a rating profile with another</sub></td>
<td align="center"><h2>4.65% → 6.65%</h2><sub>frequency deviance explained, GLM → LightGBM</sub></td>
<td align="center"><h2>0.296 → 0.328</h2><sub>pure-premium Gini, GLM → LightGBM</sub></td>
<td align="center"><h2>137.8%</h2><sub>loss ratio of the GLM insurer facing LightGBM</sub></td>
<td align="center"><h2>106.9%</h2><sub>loss ratio of the LightGBM insurer (portfolio 104.9%)</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary, Models & Hyperparameters](#data-dictionary-models--hyperparameters)
6. [Mathematical Formulation](#mathematical-formulation)
7. [Frequency and Severity Results](#frequency-and-severity-results)
8. [Tariff Ranking & Market Simulation](#tariff-ranking--market-simulation)
9. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [FAQ](#faq)
15. [Author](#author)

---

## Problem & Protocol

A motor insurer sets each premium as expected claim frequency times expected claim size. The industry standard is a pair of GLMs (Poisson for counts, Gamma for amounts) on banded rating factors. Gradient boosting usually improves the statistical fit a little, and the debate is whether that small gain is worth a less transparent tariff. `MTPLP` answers it with three steps:

- **Clean the data first.** The public freMTPL2 tables do not fully agree: `195` claim payments belong to no policy and `9,117` policies report claims without any payment. These policies are removed so that frequency, severity and pure premium are fitted on the same portfolio. Claim counts are capped at 4 and exposures at one year, as in the actuarial literature.
- **Validate without duplicated drivers.** `37.9 %` of policies share their full rating profile with at least one other policy, often the same driver whose contract was split into several lines. Every split keeps a whole profile on one side (`GroupShuffleSplit`): train 65 %, validation 15 %, test 20 %. A naive random split is run in parallel to measure the difference.
- **Judge tariffs where they compete.** Beyond Gini and double-lift charts, two insurers sell the same product, each with a tariff balanced to the same total premium; every policyholder buys the cheaper quote. The loss ratio of the business each insurer wins measures adverse selection directly.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Policy / Claim Reconciliation** | Orphan payments dropped, policies whose `ClaimNb` differs from their payment count removed, caps on counts (4) and exposure (1 year) | Frequency and severity describe the same policies |
| **Risk-Profile Grouping** | Id shared by policies with identical rating factors; grouped train / validation / test split | No driver on both sides of a split |
| **Actuarial GLM Baseline** | Poisson and Gamma GLMs on banded factors (Noll, Salzmann and Wüthrich, 2018), train-fitted scaling, reference coding | A credible regulator-style tariff |
| **LightGBM Challengers** | Poisson frequency x Gamma severity, and a direct Tweedie pure premium, all early-stopped on validation deviance | Same objective family as the GLMs |
| **Large-Claim Treatment** | Claims capped at the training 99.5 % quantile (EUR 35,379), excess spread back as a 1.413 loading | Stable severity fit, no lost premium |
| **Tariff Evaluation** | Ordered Lorenz / Gini, decile loss ratios, double-lift chart | Ranking power and calibration by segment |
| **Two-Insurer Market** | Each policyholder buys the cheaper of two validation-balanced tariffs | Adverse selection measured in loss ratio |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | OpenML ARFF files, `pandas`, `numpy` |
| **GLMs** | `scikit-learn` `PoissonRegressor` / `GammaRegressor` (Newton-Cholesky) |
| **Boosting** | `lightgbm` (`poisson`, `gamma`, `tweedie` objectives) |
| **Validation** | `scikit-learn` `GroupShuffleSplit` / `ShuffleSplit`, Poisson and Gamma deviance |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (12 tests: reconciliation, grouping, design matrix, Gini, exposure bins, market, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["freMTPL2freq + freMTPL2sev (OpenML)"] --> B["Reconcile claims, cap counts and exposure"]
    B --> C["Risk-profile id, grouped 65 / 15 / 20 split"]
    C --> D["Poisson GLM and LightGBM frequency"]
    C --> E["Gamma GLM and LightGBM severity (capped claims)"]
    C --> F["LightGBM Tweedie pure premium"]
    D --> G["Pure premiums x large-claim load, balanced on validation"]
    E --> G
    F --> G
    G --> H["Lorenz / Gini and double lift"]
    G --> I["Two-insurer market: cheaper quote wins"]
    H --> J["300 DPI PNGs & Plotly dashboard"]
    I --> J

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style G fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style I fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### Market Simulation Sequence

```mermaid
sequenceDiagram
    autonumber
    participant V as Validation policies
    participant A as Insurer A (GLM tariff)
    participant B as Insurer B (LightGBM tariff)
    participant P as Test policyholder
    V->>A: Scale tariff so premium = loaded losses
    V->>B: Scale tariff so premium = loaded losses
    P->>A: Ask for a quote
    P->>B: Ask for a quote
    A-->>P: Premium A
    B-->>P: Premium B
    P->>B: Buys the cheaper one
    Note over A,B: Loss ratio of the business each insurer won
```

---

## Data Dictionary, Models & Hyperparameters

| Variable | Meaning | GLM treatment | LightGBM |
|---|---|---|---|
| `ClaimNb` | Number of claims in the period | Target (capped at 4) | Target |
| `Exposure` | Policy duration in years | Weight (capped at 1) | Weight |
| `ClaimAmount` | Paid amount per claim (severity table) | Capped at EUR 35,379 | Same |
| `Area` | Density class A (rural) to F (urban) | Ordinal code 1-6 | Category |
| `VehPower` | Vehicle power class | Capped at 9, categorical | Raw |
| `VehAge` | Vehicle age (years) | Bands new / 1-10 / 11+ | Raw |
| `DrivAge` | Driver age (years) | 7 bands (18-20, 21-25, 26-30, 31-40, 41-50, 51-70, 71+) | Raw |
| `BonusMalus` | French bonus-malus level (50 = best, >100 = malus) | log(min(BM, 150)) | Raw |
| `VehBrand` | Vehicle brand (11 codes) | Categorical | Category |
| `VehGas` | Diesel or Regular | Binary | Category |
| `Density` | Inhabitants per km² of the driver's town | log | Raw |
| `Region` | French region (22 codes) | Categorical | Category |

| Parameter | Value |
|---|---|
| Split | grouped by risk profile: train 434,776 / validation 100,208 / test 133,912 policies |
| GLMs | L2 penalty `alpha = 1e-4`, Newton-Cholesky solver, continuous terms standardized on train |
| LightGBM | learning rate 0.03, 31 leaves, min child 400, feature / bagging fraction 0.8, L2 1.0, early stop 200 rounds on validation deviance |
| Tweedie | variance power 1.6 |
| Large claims | per-claim cap at training 99.5 % quantile, loading = uncapped / capped training losses |
| Balance | each tariff scaled so validation premium = validation loaded losses (factors 0.952 / 1.008 / 1.060) |

---

## Mathematical Formulation

### 1. Frequency and Severity

$$N_i \sim \text{Poisson}(e_i\, \lambda(x_i)), \qquad \log \lambda(x_i) = \beta_0 + x_i^\top \beta$$

Fitting the rate $N_i / e_i$ with weight $e_i$ is equivalent to a $\log e_i$ offset. Severity uses a Gamma log-link on the mean capped claim of each policy, weighted by its number of claims.

### 2. Pure Premium

$$\pi_i = c \cdot L \cdot \hat\lambda(x_i)\, \hat\mu(x_i), \qquad L = \frac{\sum_{\text{train}} \text{losses}}{\sum_{\text{train}} \text{capped losses}}$$

$c$ is the balance factor that makes validation premium equal validation loaded losses. The Tweedie model estimates $\lambda\mu$ directly.

### 3. Ordered Lorenz Curve and Gini

Policies are sorted by $\pi_i$ (safest first). With cumulative exposure share $F$ and cumulative loss share $G$:

$$\text{Gini} = 1 - 2\int_0^1 G\, dF$$

### 4. Two-Insurer Market

$$\text{policy } i \text{ buys from } A \iff \pi^A_i e_i \le \pi^B_i e_i, \qquad \text{LR}_A = \frac{\sum_{i \in A} \text{losses}_i}{\sum_{i \in A} \pi^A_i e_i}$$

---

## Frequency and Severity Results

| Frequency model | Split | Test Poisson deviance | Deviance explained | Predicted / observed claims | Trees |
|---|---|---:|---:|---:|---:|
| Poisson GLM | grouped by risk profile | 0.4558 | 4.65 % | 1.013 | |
| **LightGBM Poisson** | **grouped by risk profile** | **0.4462** | **6.65 %** | 1.013 | 301 |
| Poisson GLM | random policies | 0.4660 | 4.40 % | 0.979 | |
| LightGBM Poisson | random policies | 0.4559 | 6.46 % | 0.976 | 455 |

The gap between LightGBM and the GLM is the same under both splits (`+2.0` points). The random split does not inflate the test score here, because a minimum of 400 policies per leaf prevents memorizing individual profiles, but it does change model selection: early stopping on a validation set that shares drivers with training keeps `51 %` more trees (455 vs 301).

| Severity model (test claims) | Mean Gamma deviance |
|---|---:|
| **Training mean (no model)** | **1.1251** |
| Gamma GLM | 1.1346 |
| LightGBM Gamma | 1.1505 |

No rating factor predicts claim size: both models do worse than the training mean on new policies. Almost all of the tariff's risk differentiation comes from frequency.

---

## Tariff Ranking & Market Simulation

| Tariff (test policies) | Gini | Predicted / observed losses | Loss ratio, cheapest decile | Loss ratio, most expensive decile |
|---|---:|---:|---:|---:|
| GLM (Poisson x Gamma) | 0.2961 | 0.954 | 105.5 % | 94.1 % |
| **LightGBM (Poisson x Gamma)** | **0.3284** | 0.953 | 84.5 % | 103.7 % |
| LightGBM Tweedie (direct) | 0.3307 | 0.953 | 124.1 % | 111.1 % |

Test losses run `4.9 %` above validation, so every tariff is about `5 %` short on test; the comparison between tariffs is unaffected. The double-lift chart sorts policies by the ratio of LightGBM to GLM premium: where LightGBM charges 40 % less than the GLM (first decile), observed losses are EUR 165 per year against EUR 144 for LightGBM and EUR 247 for the GLM; where it charges 85 % more (last decile), losses are EUR 369 against EUR 333 and EUR 180.

| Market | Insurer | Market share | Premium won | Losses won | Loss ratio |
|---|---|---:|---:|---:|---:|
| GLM vs LightGBM | GLM | 41.4 % | 4.73 M | 6.52 M | **137.8 %** |
| | LightGBM | 58.6 % | 5.82 M | 6.22 M | **106.9 %** |
| GLM vs Tweedie | GLM | 46.6 % | 5.19 M | 6.86 M | 132.2 % |
| | Tweedie | 53.4 % | 5.48 M | 5.88 M | 107.3 % |
| LightGBM vs Tweedie | LightGBM | 58.8 % | 6.21 M | 6.67 M | 107.4 % |
| | Tweedie | 41.2 % | 5.10 M | 6.07 M | 119.0 % |

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard** (Lorenz curves, double lift, market loss ratios): [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/mtplp_motor_pricing_study.ipynb`](notebooks/mtplp_motor_pricing_study.ipynb)

<div align="center">
  <img src="images/mtplp_frequency_effects.png" alt="Frequency fit and effects" width="95%"/>
  <br/>
  <sub>Figure 1: Frequency deviance explained under grouped and random splits, and partial dependence of driver age and bonus-malus (GLM bands vs LightGBM).</sub>
</div>
<br/>
<div align="center">
  <img src="images/mtplp_lorenz_double_lift.png" alt="Lorenz and double lift" width="95%"/>
  <br/>
  <sub>Figure 2: Ordered Lorenz curves of the three tariffs, and double-lift chart against observed losses.</sub>
</div>
<br/>
<div align="center">
  <img src="images/mtplp_market_adverse_selection.png" alt="Market adverse selection" width="85%"/>
  <br/>
  <sub>Figure 3: Loss ratio and market share of each insurer when every policyholder buys the cheaper balanced tariff.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Install dependencies
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt

# Download the two OpenML tables (no account needed)
curl.exe -L -o data/raw/freMTPL2freq.arff https://www.openml.org/data/v1/download/20649148/freMTPL2freq.arff
curl.exe -L -o data/raw/freMTPL2sev.arff https://www.openml.org/data/v1/download/20649149/freMTPL2sev.arff

.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

The full run (two GLMs, five boosters) takes about two minutes on a laptop CPU.

---

## Project Structure

```text
MTPLP/
├── artifacts/
│   ├── dashboard.html                    # Plotly HTML dashboard
│   └── results.json                      # Full metrics export
├── data/
│   └── raw/                              # freMTPL2 ARFF files (git-ignored)
├── images/
│   ├── mtplp_frequency_effects.png
│   ├── mtplp_lorenz_double_lift.png
│   └── mtplp_market_adverse_selection.png
├── notebooks/
│   └── mtplp_motor_pricing_study.ipynb
├── src/
│   ├── core/
│   │   ├── mtplp_config.py               # Caps, split shares, GLM / LightGBM settings
│   │   └── mtplp_contracts.py            # Typed domain contracts
│   ├── ingestion/
│   │   └── fremtpl2_loader.py            # ARFF parsing and schema checks
│   ├── features/
│   │   ├── portfolio_reconciliation.py   # Claim matching, caps, risk profiles, splits, large claims
│   │   └── rating_factor_design.py       # GLM bands and scaling, LightGBM frame
│   ├── modeling/
│   │   ├── claim_frequency_models.py     # Poisson GLM / LightGBM, partial dependence
│   │   └── pure_premium_models.py        # Gamma severity, Tweedie, balance factors
│   ├── evaluation/
│   │   └── tariff_evaluation.py          # Lorenz / Gini, double lift, market simulation
│   └── visualization/
│       ├── mtplp_plotly_dashboard.py
│       └── mtplp_static_figures.py
├── tests/
│   ├── test_mtplp_pricing_and_market.py
│   └── test_elmas_compliance.py
├── ELMAS.md                              # ElmasCore development charter
├── main.py                               # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                               # One-click runner
```

---

## Scientific Conclusion

1. **LightGBM fits claim frequency better, and the gain is real.** On policies whose rating profile never appeared in training, LightGBM explains 6.65 % of the Poisson deviance against 4.65 % for the banded GLM. The difference comes from shapes the GLM bands miss: the steep risk of drivers under 25, the plateau of bonus-malus above 125, and the rise after 75.
2. **Claim size cannot be priced from these rating factors.** Neither the Gamma GLM nor LightGBM beats the training mean on test claims. Risk differentiation in motor TPL is a frequency story.
3. **A small Gini gain becomes a large loss-ratio gap in a competitive market.** Moving from Gini 0.296 to 0.328 looks marginal on a Lorenz chart. Yet when both tariffs collect the same total premium and customers buy the cheaper one, the GLM insurer keeps 41 % of the market at a 137.8 % loss ratio while the LightGBM insurer runs at 106.9 %, close to the portfolio's 104.9 %. The cruder tariff underprices exactly the risks its competitor charges more, and those risks come to it.
4. **Grouping duplicated drivers matters for model selection more than for the score.** The random split gives the same LightGBM-over-GLM gap but early-stops 51 % later, because its validation set shares drivers with training.

Limitations: one year of data without policy history, so no experience rating; the market is a deterministic cheapest-quote rule without expenses, loyalty or price elasticity; the 9,117 policies dropped for missing payments may not be random; the reconciled portfolio still contains the data errors documented by the CASdatasets maintainers.

---

## Roadmap

- [x] Policy / claim reconciliation and risk-profile grouped validation
- [x] Poisson / Gamma GLM baseline and LightGBM challengers
- [x] Lorenz / Gini, double lift and two-insurer market
- [ ] Price elasticity and retention in the market simulation
- [ ] GLM with LightGBM-derived interactions (explainable challenger)
- [ ] Spatial smoothing of `Region` / `Density` effects
- [ ] Fairness audit of age-based pricing

---

## FAQ

**Why drop 9,117 policies instead of imputing their claim amounts?**  
Their claims have no payment record, so their losses are unknown. Keeping them with zero losses would make frequency and pure premium disagree; imputing would invent data. The removal is 1.3 % of policies.

**Why is the Tweedie tariff's decile pattern odd?**  
Its loss ratio is above 100 % in both the cheapest and the most expensive decile. A direct Tweedie model on a 5 % claim rate learns frequency and size together and is noisier at the extremes; it ranks well overall (best Gini) but loses to the two-part LightGBM in the head-to-head market.

**Is a 137.8 % loss ratio realistic?**  
It is the outcome of a frictionless market in which every customer switches to save a single euro. Real markets react more slowly, but the direction is the one observed when a competitor introduces a sharper tariff.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
