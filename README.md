# Statistical Analysis of PSA Grading Standards Over Time (Pokémon TCG)

Empirical and econometric analysis quantifying how PSA's grading thresholds for Pokémon TCG cards have evolved from pre-2020 (`<45M` certificates) through 2026 (`135M+` certificates), explicitly controlling for physical card aging, remaining raw supply depletion ("cream-skimming"), and crack-out survivorship bias.

All raw/processed CSV datasets, `statsmodels` regression scripts, sample sizes ($N$), raw slab counts, standard errors, and $p$-values are included in this repository so every table and figure can be verified directly.

---

## 1. Data Sources & Sample Sizes

| File | Source & Scope | Sample Size ($N$) | Role in Analysis |
| :--- | :--- | ---: | :--- |
| `data/psa_84_sets_pop_census.csv` | Official PSA Population Report counts aggregated via Pikawiz across 84 major English Pokémon sets (1999 *Base Set* – 2025 *Destined Rivals*) | **10,037,279** official PSA slabs (`8,069,862` holos/ultra-rares) | Macro gem-rate baseline, including `4,780,111` pack-fresh modern holos (*Sword & Shield* vs. *Scarlet & Violet*) |
| `data/dppt_hgss_cards_pop.csv` & `data/english_lvx_68_cards_pop.csv` | Card-level official PSA 1–10 populations across *Diamond & Pearl*, *Platinum*, and *HGSS* sets, covering all 68 English Lv.X cards (`56` pack-pulled set Lv.X, `12` promos) | **43,269** official PSA Lv.X slabs (`34,033` pack-pulled set Lv.X) | Within-set foil-sheet supply-depletion elasticity (`ln(pop)` with set fixed effects) |
| `data/master_slabs_panel.csv` | Longitudinal graded auction & Vault records (Fanatics Collect / PWCC Marketplace archive, July 2014 – Nov 2026), queried by set/species rather than grade | **10,187** slabs (`7,310` PSA; **`5,028`** w/ verified numeric PSA certs `1M–183M`; `2,522` CGC; `193` BGS) | Sequential cert-regime trajectories, zero-survivorship contemporaneous tests, multi-era APC models, English vs. Japanese DiD, and paid market prices |
| `data/raw_card_centering_320.csv` | Physically measured front Left/Right and Top/Bottom border shares on raw candidate Pokémon cards (GemSnipe) | **320** raw Pokémon cards | Mechanical pass/fail impact of PSA's Jan 2025 5-point front centering tightening (`60/40` -> `55/45` on PSA 10, down through PSA 7) |
| `data/slab_subgrades_3156.csv` | Slab-level Surface, Corners, Edges, and Centering subgrades cross-referenced with overall grades | **3,156** slabs (`1,325` PSA) | Minimum-subgrade bottleneck verification ($r = 0.9915$) |

---

## 2. Core Empirical Findings (Raw Counts + Percentages)

### Finding 1: Zero-Survivorship Contemporaneous Shift on Clean (NM+) 2007–2010 Lv.X Cards

Comparing old certificates resold *today* against newly graded certificates can overstate historical leniency if lower-grade slabs were cracked out over the intervening years ("crack-out survivorship bias"). To eliminate crack-out bias, the table below compares **2017–2021 slabs sold contemporaneously in 2017–2021** against newly graded **2025 (`100M–135M`)** and **2026 (`135M+`)** slabs, restricted strictly to Near-Mint+ (`PSA 7–10`) so played childhood binder submissions (`PSA 1–6`) do not skew the denominator:

![Contemporaneous Lv.X Grade Flip](figures/x_finding1_grade_flip.png)

| Grading / Sale Window | NM+ Sample ($n$) | PSA 10 Count | PSA 9 Count | PSA 8 Count | PSA 7 Count | PSA 9+10 Share (`k / n`) | PSA 7 Share (`k / n`) | Mean NM+ Grade |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2017–2021 Contemporaneous** (Sold 2017–21) | **128** | 25 | 60 | 32 | 11 | **66.4%** (`85 / 128`) | **8.6%** (`11 / 128`) | 8.77 |
| **2022–2024 Sold** (All Sold 2022–24) | **383** | 48 | 158 | 134 | 43 | **53.8%** (`206 / 383`) | **11.2%** (`43 / 383`) | 8.55 |
| **2025 Post-Rewrite** (`100M–135M` Certs)* | **133** | 5 | 19 | 57 | 50 | **18.0%** (`24 / 133`) | **37.6%** (`50 / 133`) | 7.84 |
| **2026 Current** (`135M+` Certs) | **122** | 3 | 4 | 40 | 75 | **5.7%** (`7 / 122`) | **61.5%** (`75 / 122`) | 7.47 |

*\*Note: 2025 (`n = 133`) includes 2 half-grade `PSA 8.5` slabs (`5 + 19 + 2 + 57 + 50 = 133`).*

---

### Finding 2: Adjusting for Physical Card Age & Raw Supply Depletion ("Cream-Skimming")

To test whether the drop is simply driven by vintage sets aging or having fewer clean ungraded copies left over time, we run two independent identification tests:

![Iso-Age 16-20 Year Old English Holos](figures/x_finding2_same_age_holos.png)

#### A. Iso-Age Cohort Comparison (Holding Card Age at Grading Fixed at 16–20 Years, $N = 1,464$)

Comparing English Pokémon holos that were **all 16–20 years old at the moment PSA graded them** across five sequential certificate regimes (`data/master_slabs_panel.csv`):

| Grading Regime (Cert Block) | Sets Aged 16–20 Yrs at Grading | NM+ Sample ($n$) | PSA 9+10 (`k / n`) | PSA 7 (`k / n`) | Mean NM+ Grade |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Pre-2020 (`<45M`)** | 1999–2003 WOTC / E-Card | **834** | **71.8%** (`599 / 834`) | **6.7%** (`56 / 834`) | 8.91 |
| **2020–2021 (`45M–63M`)** | 2001–2005 Neo / E-Card / EX | **143** | **70.6%** (`101 / 143`) | **6.3%** (`9 / 143`) | 8.91 |
| **2022–2024 (`63M–100M`)** | 2004–2008 EX / Early DP | **220** | **70.5%** (`155 / 220`) | **5.0%** (`11 / 220`) | 8.99 |
| **2025 (`100M–135M`)** | 2006–2009 Late EX / DP / Plat | **142** | **19.7%** (`28 / 142`) | **35.9%** (`51 / 142`) | 7.88 |
| **2026 (`135M+`)** | 2007–2009 DP / Platinum | **125** | **6.4%** (`8 / 125`) | **60.8%** (`76 / 125`) | 7.49 |

#### B. Within-Set Foil-Sheet Supply-Depletion Elasticity ($N = 34,033$ Official PSA Slabs)

Within any 2007–2009 expansion, all pack-pulled Lv.X cards were printed on the same uncut foil sheet at identical pack pull rates, yet chase cards (*Supreme Victors* Charizard G: `2,813` graded; *Arceus* Gengar: `1,969` graded) were extracted **4x to 11x more heavily** than unpopular Lv.X cards on the same sheet (*Arceus* Tangrowth: `507` graded; *Legends Awakened* Rhyperior: `243` graded).

- Estimating a population-weighted within-set fixed-effects regression (`p7_nm_pct ~ ln(total_pop) + Set_FE` across all `56` pack-pulled English Lv.X cards, `26,400` NM+ slabs) yields **$\beta_{\ln(\text{pop})} = +3.57\text{ pp}$** ($\text{SE} = 1.47, p = 0.0195$). Doubling cumulative graded volume ($\Delta \ln = \ln 2 = 0.693$) raises PSA 7 share by **`+2.47 pp`** (`4.7%` of the observed `+52.89 pp` shift).
- In longitudinal cert microdata (`45M–100M` vs. `100M+`), lightly graded Lv.X species (`Pop <= 800`, `n = 182`) jumped **`+37.5 pp`** into PSA 7 (`9.7%` -> `47.2%`), matching heavily mined chase Lv.X species (`Pop > 800`, `n = 389`, `9.0%` -> `50.0%`).
- Combining within-set depletion (`+2.5 pp`, `4.7%`) and 6 additional years of storage age from the multi-era APC quadratic slope (`+4.7 pp`, `8.9%`), **confounding variables explain `13.6%` (`+7.2 pp`) of the `+52.9 pp` PSA 7 surge, while `86.4%` (`+45.7 pp`) reflects stricter PSA grading thresholds.**

---

### Finding 3: Cross-Era Replication Across All of Pokémon (1999 WOTC to Pack-Fresh Modern)

![Cross-Era High Grade Drop](figures/x_finding3_all_pokemon_eras.png)

| Pokémon Cohort | Data Source & Sample Size | Earlier Baseline | Current Stricter Regime | Change |
| :--- | :--- | ---: | ---: | ---: |
| **Pack-Fresh Modern Holos** (*SWSH* vs. *Scarlet & Violet*, Age 0) | Official PSA Pop Report (`4,780,111` holos across 21 sets) | **55.92%** PSA 10 (`849,183 / 1,518,627`) | **38.55%** PSA 10 (`1,257,187 / 3,261,484`) | **-17.37 pp** |
| **1999–2003 Classic WOTC** (`21+` yrs old at grading, NM+) | Cert Panel (`n = 575` NM+ slabs) | **71.7%** PSA 9+10 (`71 / 99`, `<45M`) | **32.5%** PSA 9+10 (`50 / 154`, `135M+`) | **-39.2 pp** |
| **2004–2006 EX-Era Silver-Border `ex`** (NM+) | Cert Panel (`n = 586` NM+ slabs) | **71.0%** PSA 9+10 (`22 / 31`, `82–100M`) | **26.8%** PSA 9+10 (`15 / 56`, `135M+`) | **-44.2 pp** |
| **2007–2010 English Lv.X** (Contemporaneous NM+) | Cert Panel (`n = 766` NM+ slabs) | **66.4%** PSA 9+10 (`85 / 128`, `2017–21`) | **5.7%** PSA 9+10 (`7 / 122`, `135M+`) | **-60.7 pp** |
| **2007–2010 Japanese Lv.X** (Media Factory cardstock, NM+) | Cert Panel (`n = 1,284` post-45M NM+ slabs) | **79.9%** PSA 10 (`45M–100M`) | **58.0%** PSA 10 (`100M+`) | **-21.9 pp** |

---

### Finding 4: Econometric Specifications & Expected Market Value Impact

#### Multi-Era APC Fixed-Effects Regression ($N = 3,263$ Cert-Numbered English NM+ Slabs, HC3 Robust SEs)

Estimating `Y ~ Period_Regime + Age + Age^2 + Resale_Lag + Weekly_Auction + Set_Era_FE` across all English Pokémon eras simultaneously (`2020–2021 Boom [45M–63M]` = reference `0.00`):

| Parameter | Effect on `P(PSA 7 \| NM+)` (pp) | Robust SE | $p$-value | Effect on `P(PSA 9+10 \| NM+)` (pp) | Robust SE | $p$-value |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Pre-2020 (<45M)` | -2.65 | 1.67 | `0.114` | **+12.62** | 2.74 | `4.21e-06` |
| `2020–21 Boom (45M–63M)` | `0.00 (ref)` | -- | -- | `0.00 (ref)` | -- | -- |
| `2022–24 (63M–100M)` | -6.59 | 1.98 | `8.96e-04` | +3.73 | 3.35 | `0.266` |
| `2025 Post-Rewrite (100M–135M)` | **+8.92** | 3.27 | `6.35e-03` | **-20.12** | 4.25 | `2.16e-06` |
| `2026 Current (135M+)` | **+21.51** | 3.36 | **`1.46e-10`** | **-28.48** | 4.13 | **`5.25e-12`** |
| `Physical Card Age (per yr)` | +3.00 | 0.75 | `6.43e-05` | -5.11 | 0.97 | `1.35e-07` |
| `Physical Card Age^2` | -0.074 | 0.024 | `2.10e-03` | +0.085 | 0.029 | `3.35e-03` |
| `Resale Lag (Survivorship Control)` | -1.09 | 0.23 | `2.84e-06` | +0.85 | 0.39 | `0.030` |

#### Ordered Probit Counterfactual & Expected Graded Value ($N = 855$ NM+ Slabs; $N = 675$ Verified Paid 2024–2026 Sales (`640` in PSA 7–10))

In latent standard-normal quality units (`OrderedModel(..., distr="probit")`), PSA raised effective grade cutoffs by **`+1.011 SD`** ($z = -5.59, p = 2.27 \times 10^{-8}$) between 2020–2021 and 2026, and **`+1.616 SD`** relative to Pre-2020. Valued at verified 2024–2026 paid English Set Lv.X medians (`PSA 7 = $216.00`, `PSA 8 = $317.50`, `PSA 9 = $999.00`, `PSA 10 = $22,800.00`):

![Expected Value Impact](figures/x_finding5_expected_value.png)

| Grading Standard Regime | Counterfactual per 100 Identical NM+ Cards (`10 / 9 / 8 / 7`) | Full Expected Value (USD) | Conservative EV (Capping PSA 10 at PSA 9 = `$999`) |
| :--- | :--- | ---: | ---: |
| **Pre-2020 (`<45M`)** | `13.1 / 45.0 / 32.7 / 9.2` | **$3,563.96** | **$704.31** |
| **2020–2021 (`45M–63M`)** | `4.2 / 30.2 / 42.1 / 23.4` | **$1,447.23** | **$528.47** |
| **2022–2024 (`63M–100M`)** | `5.5 / 33.8 / 41.1 / 19.6` | **$1,767.44** | **$564.86** |
| **2025 (`100M–135M`)** | `1.3 / 16.9 / 40.4 / 41.4` | **$675.77** | **$398.97** |
| **2026 Current (`135M+`)** | `0.3 / 7.6 / 30.9 / 61.2` | **$376.78** | **$309.24** |

---

## 3. Methodological Note: Why Aggregate GemRate "TCG" Line Charts Suffer from Simpson's Paradox

Commentators occasionally point to aggregate monthly "TCG Gem Rate" trackers (e.g., GemRate's top-level TCG category) showing overall TCG gem rates rebounding toward `~65%–70%` and conclude that PSA's TCG grading standards did not tighten. That inference commits **Simpson's Paradox** (uncontrolled composition shift):

1. **Pooled Language & Game Composition:** Top-level "TCG" buckets pool **Japanese Pokémon** and **One Piece TCG** (printed in Japan with near-zero border variance and clean die-cutting, routinely gemming at `75%–85%`) directly alongside **English US-printed Pokémon** (`38.6%` modern holo gem rate in *Scarlet & Violet*). As Japanese Pokémon and One Piece grew rapidly as a share of total monthly TCG submissions in 2024–2026, the *blended* TCG average rose mechanically even as *both* underlying distributions tightened.
2. **Direct Within-Dataset Proof (`N = 1,830` English vs. Japanese Lv.X Slabs):** When language and set era are held constant inside `data/master_slabs_panel.csv`, **Japanese Lv.X PSA 10 rates also fell `-21.9 pp` post-100M** (`79.9%` -> `58.0%`), shifting into PSA 9 (`17.2%` -> `32.1%`), while **English Lv.X** (starting lower on the centering/edge distribution) shifted `-46.6 pp` further out of PSA 9/10 and `+40.5 pp` further into PSA 7 (Difference-in-Differences $p = 1.06 \times 10^{-28}$).
3. **Rulebook Mechanism (`Jan 12–24, 2025`):** Archived captures of `psacard.com/gradingstandards` (`20250112215218` vs. `20250124105846`) confirm PSA tightened written front centering tolerances by 5 points across **PSA 10 (`60/40` -> `55/45`), PSA 9 (`65/35` -> `60/40`), PSA 8 (`70/30` -> `65/35`), and PSA 7 (`75/25` -> `70/30`)** simultaneously. Across `N = 320` physically measured raw cards (`data/raw_card_centering_320.csv`), `60/40` -> `55/45` reduces two-axis front centering pass rates from **`89.7%` (`287 / 320`) to `48.1%` (`154 / 320`)**, mechanically dropping the maximum centering-eligible tier on **`50.0%` (`160 / 320`)** of raw cards.

---

## 4. Reproducing All Tables & Figures

```bash
git clone https://github.com/aidank1234/psa-grading-standards.git
cd psa-grading-standards
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full econometric suite & print regression / count tables
python scripts/run_econometrics.py

# 2. Regenerate summary PNG figures in ./figures/
python scripts/generate_charts.py
```

Additional multi-panel diagnostic figures (`fig1_lvx_grade_evolution.png` through `fig7_social_infographic_summary.png`) are also available in `./figures/`.
