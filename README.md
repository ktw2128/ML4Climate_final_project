# Predicting U.S. Agricultural Soil N₂O Emissions and Emission Factors with Machine Learning

Kira Wiesinger

ML4Climate Fall 2026 Final Project

AI-use statement: Google Gemini was used as a Socratic tutor to help with debugging, syntax questions (Python, Scikit-Learn, XGBoost, and matplotlib), and conceptual clarification, following the three Socratic mode rules on the ML4Climate course website.

## Overview
This project develops and evaluates nonlinear Tier-2 machine learning models (Random Forest and XGBoost) to predict area-scaled monthly soil nitrous oxide (N₂O) emissions (log₁₀(kg N ha⁻¹ month⁻¹)) and control-corrected direct emission factors (log₁₀(EF₁)) across conterminous U.S. croplands and grasslands.

**Monthly N₂O Emissions (log₁₀(kg N ha⁻¹ month⁻¹)):** Model performance is compared across a mean Dummy baseline, Linear regression, Ridge regression, a Variance Inflation Factor (VIF > 5)-reduced Generalized Linear Model, initial and tuned Random Forest and XGBoost models, and the conterminous U.S. GLM results from Xia et al. (2024). To keep observations from the same study from appearing in both training and validation splits, hyperparameter tuning and primary model evaluation use 5-fold GroupKFold grouped by Study No., alongside 5-fold GroupKFold grouped by Ecosystem Services Market Consortium (ESMC) region to test spatial generalization. Out-of-study predictive uncertainty is quantified using Random Forest ensemble spread (5th–95th tree percentiles), split-conformal 90% prediction intervals, and stratified error analysis by ESMC, N input type, Texture group, and emission quartile.

**Control-Corrected Emission Factors (log₁₀(EF₁)):** Model performance is compared against the IPCC Tier-1 (1.0%) constant default (0.0 in log₁₀ space), a mean Dummy baseline, Linear regression, Ridge regression, the VIF-reduced GLM, and initial and tuned Random Forest and XGBoost models. To keep observations in the same study from appearing in both training and validation splits, all cross-validation and hyperparameter tuning use 5-fold GroupKFold grouped by Study No. Out-of-study predictive uncertainty is quantified using Random Forest ensemble spread (5th–95th tree percentiles), split-conformal 90% prediction intervals, and stratified error analysis across ESMC, N input type, Texture group, and EF₁ quartile.

---

## Dataset
The analysis uses the U.S. agricultural soil N₂O meta-database compiled by Xia et al. (2024), which contains 1,883 treatment-year/measurement season observations across 139 field studies published between 1990 and 2020.

### Filtering & Target Definitions
1. Fertilized Monthly N₂O (n = 1,211):
   - Filtered to fertilized treatments with non-null measurement duration (months, n = 1,224), computing `monthly N2O = Cumulative N2O (kg N/ha) / months`.
   - Restricted to strictly positive fluxes (`monthly N2O > 0`, n = 1,211) and transformed to `log₁₀(monthly N2O)`.
2. Control-Corrected Emission Factor (EF₁, n = 794):
   - Uses EF₁ (%) corrected by control (n = 852 non-null rows within the fertilized subset).
   - Restricted to strictly positive values (`EF₁ > 0`, n = 794) and transformed to `log₁₀(EF₁)`.

### Predictors
- Continuous/Numerical (12): Total N (kg N/ha), Topsoil SOC content (g/kg), Topsoil pH, BD (g/cm³), Clay (%), Sand (%), prcp for measured period (mm), Annual prcp (mm), temp for measured period (C), Annual temp (C), EL (elevation), SL (slope). Transformation: Standardized using `StandardScaler()` inside a `ColumnTransformer` fit strictly on each training fold to prevent data leakage.
- Categorical (9): N input type, Till group, Irr, Tile drain, N₂O reducing practice, Crop measured for the period, ESMC, Text group, Drain class. Encoding: One-hot encoded using OneHotEncoder(handle_unknown="ignore", sparse_output=False) inside the ColumnTransformer (fit on training folds only).
- VIF-Reduced GLM Subset (17): Iterative removal of covariates with VIF > 5 which drops 4 covariates: Crop measured for the period, ESMC, Text group, and Drain class. The GLM pipeline uses OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False) to avoid dummy-variable multicollinearity.

---
## Analysis

### Observed vs. Predicted Diagnostics (5-Fold GroupKFold Out-of-Fold)
- **Methodology:** Pooled out-of-fold predictions are generated for the tuned XGBoost and tuned Random Forest models using cross_val_predict with 5-fold GroupKFold grouped by study number. These out-of-fold predictions are scored using pooled R² and RMSE and plotted against observed values in log₁₀ space alongside a 1:1 reference line to diagnose systematic bias and compression toward the mean.
- **log₁₀(Monthly N₂O):** Pooled out-of-fold predictions achieve R² = 0.20 (RMSE = 0.44 log₁₀) for Tuned XGBoost and R² = 0.19 (RMSE = 0.45 log₁₀) for Tuned Random Forest. Both models track the 1:1 line across the bulk of observations but pull predictions toward the middle, overpredicting very low fluxes and underpredicting high-emission spikes.
- **log₁₀(EF₁):** Pooled out-of-fold predictions achieve R² = 0.15 (RMSE = 0.59 log₁₀) for Tuned Random Forest and R² = 0.14 (RMSE = 0.59 log₁₀) for Tuned XGBoost. Predictions show similar trends of pulling predictions toward the middle. This illustrates that the constant IPCC Tier-1 1.0% default (log₁₀ = 0.0) overpredicts most observations.

### Feature Importance vs. Out-of-Fold Permutation Importance
- **Methodology:** Built-in feature importance (impurity reduction for Random Forest; normalized gain for XGBoost) measures how strongly encoded features drive splits during training. 5-fold GroupKFold permutation importance (n_repeats=10) measures the mean decrease in out-of-study validation R² when each original predictor is shuffled on held-out studies.
- **log₁₀(Monthly N₂O) Drivers:** For Tuned XGBoost, normalized gain determines that important predictors are prcp for measured period (mm), elevation ('EL'), non-irrigated status ('Irr_N'), Total N (kg N/ha), Sand (%), Soy and Corn Belt region, and Corn crop. Out-of-fold permutation importance determines that the strongest generalizable predictors are prcp for measured period (mm), Total N (kg N/ha), temp for measured period (C), elevation, slope ('SL'), and Crop measured for the period, whereas 'Irr', 'Tile drain', and 'N2O reducing practice' drop to near zero out-of-study.
- **log₁₀(EF₁) Drivers:** Across both Tuned Random Forest and Tuned XGBoost, out-of-fold permutation importance consistently ranks temp for measured period (C), prcp for measured period (mm), and Total N (kg N/ha) as the top three generalizable drivers, with smaller contributions from 'Irr' (Random Forest), slope (XGBoost), N₂O reducing practice, and elevation. By contrast, XGBoost training gain places high weight on categorical covariates (Text group, ESMC, Tile drain) that contribute little to out-of-study R².

### Uncertainty Quantification
- **Methodology:** Within each 5-fold GroupKFold (Study No.) split, I compared raw Random Forest ensemble intervals (5th–95th tree percentiles) against study-grouped split-conformal 90% prediction intervals calibrated on a 20% held-out GroupShuffleSplit subset of each training fold using the 90th percentile of absolute residuals.
- **log₁₀(Monthly N₂O):** Raw Random Forest intervals are too narrow on unseen studies, capturing only 78.6% of true values instead of the target 90%. Study-grouped split-conformal 90% prediction intervals restore calibration to 92.5% coverage for Tuned Random Forest and 92.6% coverage for Tuned XGBoost.
- **log₁₀(EF₁):** Study-grouped split-conformal 90% prediction intervals achieve 92.1% actual coverage for Tuned Random Forest (mean width: 2.191 log₁₀) and 90.3% actual coverage for Tuned XGBoost.

### Stratified Error
- **Methodology:** Out-of-fold predictions and empirical 90% interval coverage are grouped by ESMC region, N input type, Text group, and target quartile to evaluate subgroup sample size, R², RMSE, MAE, mean bias, and calibration consistency across subgroups.
- **log₁₀(Monthly N₂O) (Conformal XGBoost):** Accuracy and 90% interval coverage are strongest in the Soy and Corn Belt, fine soils, and inorganic N. They are lowest in coarse soils, organic N, and California.
- **log₁₀(EF₁) (Conformal Random Forest):** Fine soils, organic N, and the Southern Great Plains show the strongest fit, while conformal calibration keeps coverage near or above 90% across most regions except the Northern Great Plains.

---

## Repository Structure
```text
.
├── N2O_emissions_project.ipynb          # Main analysis, modeling, and plotting notebook
├── Soil_N2O_Database_2024.xlsx        # Xia et al. (2024) U.S. Soil N2O Database
├── figures/                           # Output directory for saved PNGs
└── README.md                          # Reproduction instructions
```