#!/usr/bin/env python3
"""
Econometric & Statistical Analysis of PSA Grading Standards Over Time (Pokemon TCG)

Reproduces all tables, regression estimates, standard errors, p-values, and
counterfactual distributions directly from ./data/ and writes summary output
to ./data/econometric_results.json.

Models estimated:
1. Official PSA Population Report Census across 84 English sets (N = 10,037,279 slabs)
   and Within-Set Foil-Sheet Supply-Depletion WLS Elasticity (56 pack-pulled Lv.X cards, N = 34,033 slabs)
2. Zero-Survivorship Contemporaneous Comparison & High- vs. Low-Depletion Sibling Split
3. Multi-Era Age-Period-Cohort (APC) OLS Regressions (HC3 robust SEs) & Iso-Age Matrix (N = 3,263 NM+ English slabs)
4. Ordered Probit Maximum-Likelihood Estimation of Latent Grading Cutoffs (N = 855 NM+ English Lv.X slabs)
5. English vs. Japanese Lv.X Difference-in-Differences (N = 1,830 post-45M slabs) & Local RDiT at Cert #100,000,000
6. Expected Graded Value (EGV) Valuation at 2024-2026 Paid Market Medians (N = 640 paid sales)
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_PATH = DATA_DIR / "econometric_results.json"


def extract_reg_table(model):
    out = {}
    for k in model.params.index:
        out[k] = {
            "coef": float(model.params[k]),
            "se": float(model.bse[k]),
            "t_or_z": float(model.tvalues[k]),
            "pval": float(model.pvalues[k]),
        }
    out["_meta"] = {"nobs": int(model.nobs), "r2": float(getattr(model, "rsquared", np.nan))}
    return out


def run_all_models():
    results = {}

    df = pd.read_csv(DATA_DIR / "master_slabs_panel.csv")
    sets_pop = pd.read_csv(DATA_DIR / "psa_84_sets_pop_census.csv")
    cards_pop = pd.read_csv(DATA_DIR / "dppt_hgss_cards_pop.csv")
    cent_df = pd.read_csv(DATA_DIR / "raw_card_centering_320.csv")
    sub_df = pd.read_csv(DATA_DIR / "slab_subgrades_3156.csv")

    psa_cert = df[
        (df["grader"] == "PSA")
        & df["cert_num"].between(1e6, 205e6)
        & df["grade_num"].between(1, 10)
        & df["rel_year"].notna()
    ].copy()

    print(f"Loaded longitudinal slab panel: N = {len(df):,} total slabs ({len(psa_cert):,} cert-numbered PSA slabs)")

    results["sample_overview"] = {
        "total_slabs_harvested": int(len(df)),
        "valid_grade_slabs": int(df["grade_num"].between(1, 10).sum()),
        "psa_slabs_total": int((df["grader"] == "PSA").sum()),
        "psa_cert_slabs": int(len(psa_cert)),
        "cgc_slabs_total": int((df["grader"] == "CGC").sum()),
        "bgs_slabs_total": int((df["grader"] == "BGS").sum()),
        "psa_census_sets_count": int(len(sets_pop)),
        "psa_census_total_official_slabs": int(sets_pop["total_pop"].sum()),
        "english_lvx_official_cards": int(cards_pop["is_lvx"].sum()),
        "english_lvx_official_pop": int(cards_pop.loc[cards_pop["is_lvx"], "total_pop"].sum()),
        "centering_raw_cards_n": int(len(cent_df)),
        "subgrade_slabs_n": int(len(sub_df)),
    }

    # -------------------------------------------------------------------------
    # 1. Official PSA Pop Report Census (84 Sets, N = 10,037,279 Slabs)
    #    & Within-Set Foil-Sheet Supply-Depletion Elasticity
    # -------------------------------------------------------------------------
    sets_pop["nm_plus_pop"] = sets_pop["psa10"] + sets_pop["psa9"] + sets_pop["psa8"] + sets_pop["psa7"]
    sets_pop["holo_nm_pop"] = (
        sets_pop["holo_psa10"] + sets_pop["holo_psa9"] + sets_pop["holo_psa8"] + sets_pop["holo_psa7"]
    )

    def set_era_label(y):
        if y <= 2003:
            return "1999-2003 WOTC / E-Card"
        if y <= 2006:
            return "2004-2006 EX Era"
        if y <= 2009:
            return "2007-2009 DP & Platinum (Lv.X Era)"
        if y <= 2011:
            return "2010-2011 HGSS (Prime Era)"
        if y <= 2016:
            return "2012-2016 BW & XY"
        if y <= 2019:
            return "2017-2019 Sun & Moon"
        if y <= 2022:
            return "2020-2022 Sword & Shield"
        return "2023-2025 Scarlet & Violet"

    sets_pop["era_name"] = sets_pop["release_year"].map(set_era_label)
    era_census = sets_pop.groupby("era_name").agg(
        n_sets=("slug", "count"),
        total_pop=("total_pop", "sum"),
        psa10=("psa10", "sum"),
        psa9=("psa9", "sum"),
        psa8=("psa8", "sum"),
        psa7=("psa7", "sum"),
        nm_plus_pop=("nm_plus_pop", "sum"),
        holo_total_pop=("holo_total_pop", "sum"),
        holo_psa10=("holo_psa10", "sum"),
        holo_psa9=("holo_psa9", "sum"),
        holo_psa8=("holo_psa8", "sum"),
        holo_psa7=("holo_psa7", "sum"),
        holo_nm_pop=("holo_nm_pop", "sum"),
    )
    era_census["all_gem_rate"] = (100 * era_census["psa10"] / era_census["total_pop"]).round(2)
    era_census["holo_gem_rate"] = (100 * era_census["holo_psa10"] / era_census["holo_total_pop"]).round(2)
    era_census["holo_p9_10_nm"] = (
        100 * (era_census["holo_psa10"] + era_census["holo_psa9"]) / era_census["holo_nm_pop"]
    ).round(2)
    era_census["holo_p7_nm"] = (100 * era_census["holo_psa7"] / era_census["holo_nm_pop"]).round(2)

    print("\n=== OFFICIAL PSA POP CENSUS ACROSS 84 SETS (N = 10,037,279 SLABS) ===")
    print(era_census[["n_sets", "total_pop", "holo_total_pop", "holo_gem_rate", "holo_p9_10_nm", "holo_p7_nm"]].to_string())
    results["macro_era_census"] = era_census.reset_index().to_dict(orient="records")

    lvx_set_cards = cards_pop[cards_pop["card_class"] == "LV.X_Set"].copy()
    lvx_set_cards["ln_pop"] = np.log(lvx_set_cards["total_pop"])
    lvx_set_cards["nm_mean_grade"] = (
        10 * lvx_set_cards["psa10"]
        + 9 * lvx_set_cards["psa9"]
        + 8 * lvx_set_cards["psa8"]
        + 7 * lvx_set_cards["psa7"]
    ) / lvx_set_cards["nm_plus_pop"]
    lvx_set_cards["p7_nm_pct"] = 100.0 * lvx_set_cards["psa7"] / lvx_set_cards["nm_plus_pop"]
    lvx_set_cards["p9_10_nm_pct"] = 100.0 * (lvx_set_cards["psa10"] + lvx_set_cards["psa9"]) / lvx_set_cards["nm_plus_pop"]

    mod_dep_p7 = smf.wls("p7_nm_pct ~ ln_pop + C(slug)", data=lvx_set_cards, weights=lvx_set_cards["nm_plus_pop"]).fit()
    mod_dep_p910 = smf.wls("p9_10_nm_pct ~ ln_pop + C(slug)", data=lvx_set_cards, weights=lvx_set_cards["nm_plus_pop"]).fit()
    mod_dep_mean = smf.wls("nm_mean_grade ~ ln_pop + C(slug)", data=lvx_set_cards, weights=lvx_set_cards["nm_plus_pop"]).fit()

    print("\n=== WITHIN-SET SUPPLY-DEPLETION ELASTICITY (56 PACK-PULLED LV.X CARDS, N = 34,033 SLABS) ===")
    print(
        f"  +1 ln(pop) (2.72x volume) -> P(PSA 7 | NM+): {mod_dep_p7.params['ln_pop']:+.2f} pp "
        f"(SE={mod_dep_p7.bse['ln_pop']:.2f}, p={mod_dep_p7.pvalues['ln_pop']:.4f})"
    )
    results["within_set_depletion_elasticity"] = {
        "n_cards": int(len(lvx_set_cards)),
        "total_nm_slabs": int(lvx_set_cards["nm_plus_pop"].sum()),
        "beta_ln_pop_on_p7_nm_pp": float(mod_dep_p7.params["ln_pop"]),
        "se_ln_pop_on_p7_nm_pp": float(mod_dep_p7.bse["ln_pop"]),
        "pval_ln_pop_on_p7_nm": float(mod_dep_p7.pvalues["ln_pop"]),
        "beta_ln_pop_on_p910_nm_pp": float(mod_dep_p910.params["ln_pop"]),
        "se_ln_pop_on_p910_nm_pp": float(mod_dep_p910.bse["ln_pop"]),
        "pval_ln_pop_on_p910_nm": float(mod_dep_p910.pvalues["ln_pop"]),
        "beta_ln_pop_on_mean_nm": float(mod_dep_mean.params["ln_pop"]),
        "se_ln_pop_on_mean_nm": float(mod_dep_mean.bse["ln_pop"]),
        "pval_ln_pop_on_mean_nm": float(mod_dep_mean.pvalues["ln_pop"]),
    }

    # -------------------------------------------------------------------------
    # 2. Zero-Survivorship Contemporaneous Comparison & Sibling Depletion Split
    # -------------------------------------------------------------------------
    en_lvx_cert = psa_cert[psa_cert["is_lvx_2007_2010"] & (~psa_cert["is_jp"])].copy()

    sp_pop = cards_pop[cards_pop["is_lvx"]].groupby("card_name")["total_pop"].sum().to_dict()
    sp_base_pop = {}
    for k, v in sp_pop.items():
        b = k.split()[0].strip()
        sp_base_pop[b] = sp_base_pop.get(b, 0) + v
    en_lvx_cert["species_official_pop"] = en_lvx_cert["species"].map(lambda s: sp_base_pop.get(s, 500))
    en_lvx_cert["high_depletion_card"] = en_lvx_cert["species_official_pop"] > 800

    en_nm = en_lvx_cert[en_lvx_cert["grade_num"] >= 7].copy()
    en_nm["post_100M"] = (en_nm["cert_num"] >= 100e6).astype(int)

    dep_split = (
        en_nm[en_nm["cert_num"] >= 45e6]
        .groupby(["high_depletion_card", "post_100M"])
        .agg(
            n=("grade_num", "count"),
            nm_mean=("grade_num", "mean"),
            p9_10_nm=("grade_num", lambda x: (x >= 9).mean() * 100),
            p7_nm=("grade_num", lambda x: (x == 7).mean() * 100),
        )
        .reset_index()
    )
    results["high_vs_low_depletion_lvx"] = dep_split.to_dict(orient="records")

    en_lvx_all_dated = df[
        (df["grader"] == "PSA")
        & df["is_lvx_2007_2010"]
        & (~df["is_jp"])
        & df["grade_num"].between(1, 10)
        & df["sold_yr_int"].notna()
    ].copy()
    contemp_rows = []
    for label, mask in [
        ("2017-2021 Contemporaneous (Sold 2017-21)", en_lvx_all_dated["sold_yr_int"].between(2017, 2021)),
        ("2022-2024 All Sold (Sold 2022-24)", en_lvx_all_dated["sold_yr_int"].between(2022, 2024)),
        ("2025 Contemporaneous (Cert 100-135M)", en_lvx_all_dated["cert_num"].between(100e6, 135e6)),
        ("2026 Contemporaneous (Cert 135M+)", en_lvx_all_dated["cert_num"] >= 135e6),
    ]:
        sub = en_lvx_all_dated[mask]
        nm_s = sub[sub["grade_num"] >= 7]
        contemp_rows.append(
            {
                "period": label,
                "n_all": int(len(sub)),
                "n_nm": int(len(nm_s)),
                "count_psa10": int((nm_s["grade_num"] == 10).sum()),
                "count_psa9": int((nm_s["grade_num"] == 9).sum()),
                "count_psa8": int((nm_s["grade_num"] == 8).sum()),
                "count_psa7": int((nm_s["grade_num"] == 7).sum()),
                "nm_mean": float(nm_s["grade_num"].mean()),
                "p9_10_nm": float((nm_s["grade_num"] >= 9).mean() * 100),
                "p8_nm": float((nm_s["grade_num"] == 8).mean() * 100),
                "p7_nm": float((nm_s["grade_num"] == 7).mean() * 100),
            }
        )
    print("\n=== ZERO-SURVIVORSHIP CONTEMPORANEOUS COMPARISON (ENGLISH 2007-2010 LV.X, NM+ 7-10) ===")
    print(pd.DataFrame(contemp_rows).round(2).to_string(index=False))
    results["zero_survivorship_contemporaneous"] = contemp_rows

    # -------------------------------------------------------------------------
    # 3. Multi-Era APC Regressions & Iso-Age Matrix (N = 3,263 NM+ English Slabs)
    # -------------------------------------------------------------------------
    en_all_nm = psa_cert[(~psa_cert["is_jp"]) & (psa_cert["grade_num"] >= 7) & (psa_cert["card_age_at_grading"] >= 0)].copy()
    en_all_nm["y_p7"] = (en_all_nm["grade_num"] == 7).astype(float) * 100.0
    en_all_nm["y_p9_10"] = (en_all_nm["grade_num"] >= 9).astype(float) * 100.0
    en_all_nm["age"] = en_all_nm["card_age_at_grading"]
    en_all_nm["age_sq"] = en_all_nm["age"] ** 2
    en_all_nm["resale_lag_capped"] = en_all_nm["resale_lag_yrs"].fillna(0).clip(lower=0, upper=10)
    en_all_nm["is_weekly"] = (en_all_nm["auctionType"] == "WEEKLY").astype(int)

    p_bins = [0, 45e6, 63e6, 100e6, 135e6, 210e6]
    p_labels = ["P1_Pre2020_<45M", "P2_Boom_45_63M", "P3_PostBoom_63_100M", "P4_Rule2025_100_135M", "P5_Current2026_135M+"]
    en_all_nm["period_regime"] = pd.cut(en_all_nm["cert_num"], bins=p_bins, labels=p_labels)

    en_all_nm["age_band"] = pd.cut(
        en_all_nm["age"],
        bins=[-0.1, 3.0, 9.0, 15.0, 20.0, 35.0],
        labels=["0-3 yrs", "4-9 yrs", "10-15 yrs", "16-20 yrs", "21+ yrs"],
    )
    iso_age_tbl = (
        en_all_nm.groupby(["age_band", "period_regime"], observed=False)
        .agg(
            n=("grade_num", "count"),
            count_p9_10=("grade_num", lambda x: int((x >= 9).sum())),
            count_p7=("grade_num", lambda x: int((x == 7).sum())),
            nm_mean=("grade_num", "mean"),
            p9_10_nm=("grade_num", lambda x: (x >= 9).mean() * 100),
            p7_nm=("grade_num", lambda x: (x == 7).mean() * 100),
        )
        .reset_index()
    )
    print("\n=== ISO-AGE 16-20 YR & 21+ YR COHORTS (PHYSICAL AGE HELD CONSTANT) ===")
    print(iso_age_tbl[iso_age_tbl["age_band"].isin(["16-20 yrs", "21+ yrs"])].round(2).to_string(index=False))
    results["iso_age_matrix"] = iso_age_tbl.to_dict(orient="records")

    apc_p7 = smf.ols(
        "y_p7 ~ C(period_regime, Treatment('P2_Boom_45_63M')) + age + age_sq + resale_lag_capped + is_weekly + C(era_bucket)",
        data=en_all_nm,
    ).fit(cov_type="HC3")
    apc_p910 = smf.ols(
        "y_p9_10 ~ C(period_regime, Treatment('P2_Boom_45_63M')) + age + age_sq + resale_lag_capped + is_weekly + C(era_bucket)",
        data=en_all_nm,
    ).fit(cov_type="HC3")

    print("\n=== MULTI-ERA APC OLS (HC3 ROBUST SEs, N = 3,263): DEPENDENT VAR = P(PSA 7 | NM+) ===")
    print(apc_p7.summary().tables[1])
    results["apc_regression_p7_nm"] = extract_reg_table(apc_p7)
    results["apc_regression_p910_nm"] = extract_reg_table(apc_p910)

    # -------------------------------------------------------------------------
    # 4. Ordered Probit MLE & Counterfactual 100-Card Grade Split (N = 855)
    # -------------------------------------------------------------------------
    en_lvx_nm = en_nm[en_nm["card_age_at_grading"] >= 0].copy()
    en_lvx_nm["period_regime"] = pd.cut(en_lvx_nm["cert_num"], bins=p_bins, labels=p_labels)
    en_lvx_nm["resale_lag_capped"] = en_lvx_nm["resale_lag_yrs"].fillna(0).clip(lower=0, upper=10)
    en_lvx_nm["is_weekly"] = (en_lvx_nm["auctionType"] == "WEEKLY").astype(int)
    en_lvx_nm["ln_sp_pop"] = np.log(en_lvx_nm["species_official_pop"].clip(lower=50))

    ord_df = en_lvx_nm[en_lvx_nm["grade_num"].isin([7.0, 8.0, 9.0, 10.0])].copy()
    ord_df["grade_int"] = ord_df["grade_num"].astype(int)
    reg_dummies = ["P1_Pre2020_<45M", "P3_PostBoom_63_100M", "P4_Rule2025_100_135M", "P5_Current2026_135M+"]
    for p_lab in reg_dummies:
        ord_df[p_lab] = (ord_df["period_regime"] == p_lab).astype(float)
    ord_df["promo_f"] = ord_df["is_promo"].astype(float)
    ord_df["weekly_f"] = ord_df["is_weekly"].astype(float)

    exog_cols = reg_dummies + ["resale_lag_capped", "promo_f", "weekly_f", "ln_sp_pop"]
    ord_mod = OrderedModel(ord_df["grade_int"], ord_df[exog_cols], distr="probit").fit(method="bfgs", disp=False)

    base_row = pd.DataFrame(
        {
            "P1_Pre2020_<45M": [1, 0, 0, 0, 0],
            "P3_PostBoom_63_100M": [0, 0, 1, 0, 0],
            "P4_Rule2025_100_135M": [0, 0, 0, 1, 0],
            "P5_Current2026_135M+": [0, 0, 0, 0, 1],
            "resale_lag_capped": [0.0] * 5,
            "promo_f": [0.0] * 5,
            "weekly_f": [1.0] * 5,
            "ln_sp_pop": [float(ord_df["ln_sp_pop"].median())] * 5,
        },
        index=[
            "Pre-2020 (<45M)",
            "2020-21 Boom (45-63M)",
            "2022-24 (63-100M)",
            "2025 (100-135M)",
            "2026 Current (135M+)",
        ],
    )
    pred_probs = ord_mod.predict(base_row)
    pred_probs.columns = ["P(PSA 7)", "P(PSA 8)", "P(PSA 9)", "P(PSA 10)"]
    pred_probs_pct = (pred_probs * 100.0).round(2)

    print("\n=== ORDERED PROBIT COUNTERFACTUAL (100 IDENTICAL PACK-PULLED NM+ LV.X CARDS, N = 855) ===")
    print(pred_probs_pct.to_string())
    results["ordered_probit_lvx"] = {
        "n_obs": int(ord_mod.nobs),
        "params": {k: float(ord_mod.params[k]) for k in ord_mod.params.index},
        "bse": {k: float(ord_mod.bse[k]) for k in ord_mod.bse.index},
        "pvalues": {k: float(ord_mod.pvalues[k]) for k in ord_mod.pvalues.index},
        "counterfactual_100_identical_nm_cards": pred_probs_pct.reset_index().rename(columns={"index": "regime"}).to_dict(orient="records"),
    }

    # -------------------------------------------------------------------------
    # 5. English vs. Japanese DiD & Centering Disqualification Mechanics
    # -------------------------------------------------------------------------
    both_lvx_nm = psa_cert[psa_cert["is_lvx_2007_2010"] & (psa_cert["grade_num"] >= 7) & (psa_cert["cert_num"] >= 45e6)].copy()
    both_lvx_nm["is_en"] = (~both_lvx_nm["is_jp"]).astype(int)
    both_lvx_nm["post_100M"] = (both_lvx_nm["cert_num"] >= 100e6).astype(int)
    both_lvx_nm["y_p7"] = (both_lvx_nm["grade_num"] == 7).astype(float) * 100.0
    both_lvx_nm["y_p9_10"] = (both_lvx_nm["grade_num"] >= 9).astype(float) * 100.0

    did_p7 = smf.ols("y_p7 ~ is_en * post_100M + C(species)", data=both_lvx_nm).fit(cov_type="HC3")
    did_p910 = smf.ols("y_p9_10 ~ is_en * post_100M + C(species)", data=both_lvx_nm).fit(cov_type="HC3")

    results["did_english_vs_japanese_lvx"] = {
        "n_obs": int(len(both_lvx_nm)),
        "did_p7_pp": float(did_p7.params["is_en:post_100M"]),
        "did_p7_se": float(did_p7.bse["is_en:post_100M"]),
        "did_p7_pval": float(did_p7.pvalues["is_en:post_100M"]),
        "did_p910_pp": float(did_p910.params["is_en:post_100M"]),
        "did_p910_se": float(did_p910.bse["is_en:post_100M"]),
        "did_p910_pval": float(did_p910.pvalues["is_en:post_100M"]),
    }

    # Local Interrupted-Slope / Discontinuity Spec around Cert #100,000,000 (65M-150M window)
    rd_sub = en_all_nm[en_all_nm["cert_num"].between(65e6, 150e6)].copy()
    rd_sub["c_centered_10M"] = (rd_sub["cert_num"] - 100e6) / 10e6
    rd_sub["post_100M"] = (rd_sub["cert_num"] >= 100e6).astype(int)
    rd_mod_p7 = smf.ols("y_p7 ~ post_100M + c_centered_10M + post_100M:c_centered_10M + C(era_bucket)", data=rd_sub).fit(cov_type="HC3")
    rd_mod_p910 = smf.ols("y_p9_10 ~ post_100M + c_centered_10M + post_100M:c_centered_10M + C(era_bucket)", data=rd_sub).fit(cov_type="HC3")
    print(
        f"\n=== LOCAL RDiT / INTERRUPTED-SLOPE SPEC AT CERT 100M (65M-150M, N = {len(rd_sub)}) ===\n"
        f"  Level jump in P(PSA 9/10 | NM+): {rd_mod_p910.params['post_100M']:+.2f} pp "
        f"(SE={rd_mod_p910.bse['post_100M']:.2f}, p={rd_mod_p910.pvalues['post_100M']:.4f})"
    )
    results["rdit_cert_100M"] = {
        "n_window_65_150M": int(len(rd_sub)),
        "jump_p7_pp": float(rd_mod_p7.params["post_100M"]),
        "jump_p7_se": float(rd_mod_p7.bse["post_100M"]),
        "jump_p7_pval": float(rd_mod_p7.pvalues["post_100M"]),
        "jump_p910_pp": float(rd_mod_p910.params["post_100M"]),
        "jump_p910_se": float(rd_mod_p910.bse["post_100M"]),
        "jump_p910_pval": float(rd_mod_p910.pvalues["post_100M"]),
    }

    # Cross-Grader CGC English Lv.X Robustness Check
    cgc_lvx = df[(df["grader"] == "CGC") & df["is_lvx_2007_2010"] & (~df["is_jp"]) & df["grade_num"].between(7, 10) & df["sold_yr_int"].notna()]
    cgc_pre = cgc_lvx[cgc_lvx["sold_yr_int"].between(2020, 2024)]
    cgc_post = cgc_lvx[cgc_lvx["sold_yr_int"].between(2025, 2026)]
    print(
        f"\n=== CROSS-GRADER CGC ENGLISH LV.X ROBUSTNESS CHECK (NM+ 7-10) ===\n"
        f"  2020-2024: n={len(cgc_pre)}, mean={cgc_pre['grade_num'].mean():.2f}, 9+={(cgc_pre['grade_num']>=9).mean()*100:.1f}%\n"
        f"  2025-2026: n={len(cgc_post)}, mean={cgc_post['grade_num'].mean():.2f}, 9+={(cgc_post['grade_num']>=9).mean()*100:.1f}%"
    )
    results["cgc_cross_grader_lvx"] = {
        "n_2020_2024": int(len(cgc_pre)),
        "mean_2020_2024": round(float(cgc_pre["grade_num"].mean()), 3),
        "n_2025_2026": int(len(cgc_post)),
        "mean_2025_2026": round(float(cgc_post["grade_num"].mean()), 3),
    }

    lr_dev = (cent_df["left_right_pct_left_share"] - 50.0).abs()
    tb_dev = (cent_df["top_bottom_pct_top_share"] - 50.0).abs()
    worst_ratio = 50.0 + np.maximum(lr_dev, tb_dev)
    old_caps = worst_ratio.map(lambda r: 10 if r <= 60 else (9 if r <= 65 else (8 if r <= 70 else (7 if r <= 75 else 6))))
    new_caps = worst_ratio.map(lambda r: 10 if r <= 55 else (9 if r <= 60 else (8 if r <= 65 else (7 if r <= 70 else 6))))

    results["centering_mechanics"] = {
        "n_measured_cards": int(len(cent_df)),
        "old_60_40_psa10_pass_count": int((old_caps == 10).sum()),
        "new_55_45_psa10_pass_count": int((new_caps == 10).sum()),
        "downgraded_1_tier_count": int((new_caps < old_caps).sum()),
        "downgraded_1_tier_pct": float((new_caps < old_caps).mean() * 100.0),
    }

    # -------------------------------------------------------------------------
    # 6. Economic Valuation at 2024-2026 Verified Paid Medians (N = 640)
    # -------------------------------------------------------------------------
    price_sub = df[
        (df["grader"] == "PSA")
        & df["is_lvx_2007_2010"]
        & (~df["is_jp"])
        & (~df["is_promo"])
        & (df["paymentStatus"].astype(str).str.upper() != "UNPAID")
        & (df["sold_yr_int"] >= 2024)
        & (df["price_usd"] > 5)
        & df["grade_num"].isin([6.0, 7.0, 8.0, 9.0, 10.0])
    ].copy()

    obs_medians = {int(g): round(float(price_sub[price_sub["grade_num"] == g]["price_usd"].median()), 2) for g in [6, 7, 8, 9, 10]}
    egv_table = []
    for reg_name, row_p in pred_probs.iterrows():
        ev_full = sum(row_p[f"P(PSA {g})"] * obs_medians[g] for g in [7, 8, 9, 10])
        ev_capped_9 = (
            row_p["P(PSA 7)"] * obs_medians[7]
            + row_p["P(PSA 8)"] * obs_medians[8]
            + (row_p["P(PSA 9)"] + row_p["P(PSA 10)"]) * obs_medians[9]
        )
        egv_table.append(
            {
                "regime": reg_name,
                "expected_value_full_usd": round(float(ev_full), 2),
                "expected_value_capped_at_psa9_usd": round(float(ev_capped_9), 2),
            }
        )

    print("\n=== EXPECTED GRADED VALUE AT 2024-2026 PAID MEDIANS (N = " + str(len(price_sub)) + " PAID SALES) ===")
    print("Paid medians (USD):", obs_medians)
    print(pd.DataFrame(egv_table).to_string(index=False))
    results["economic_valuation_impact"] = {
        "n_paid_sales": int(len(price_sub)),
        "paid_2024_2026_median_lvx_ladder_usd": obs_medians,
        "expected_graded_value_by_regime": egv_table,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote summary results to {RESULTS_PATH}")


if __name__ == "__main__":
    run_all_models()
