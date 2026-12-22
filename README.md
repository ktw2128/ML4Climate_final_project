# Predicting U.S. Agricultural Soil N₂O Emissions and Emission Factors with Machine Learning

Kira Wiesinger

ML4Climate Fall 2026 Final Project

AI-use statement: Google Gemini was used as a Socratic tutor to help with debugging, syntax questions (Python, Scikit-Learn, XGBoost, and matplotlib), and conceptual clarification, following the three Socratic mode rules on the ML4Climate course website. 

## Overview
This project develops and evaluates nonlinear Tier-2 machine learning models (Random Forest and XGBoost) to predict area-scaled monthly soil nitrous oxide ($N_2\text{O}$) emissions ($(\log_{10}(\text{kg N ha}^{-1}\text{ month}^{-1}))$) and control-corrected direct emission factors ($(\log_{10}(\text{EF}_1))$) across conterminous U.S. croplands and grasslands.

**Monthly $\text{N}_2\text{O}$ Emissions ($\log_{10}(\text{kg N ha}^{-1}\text{ month}^{-1})$):** Model performance is compared across a mean Dummy baseline, Linear regression, Ridge regression, a Variance Inflation Factor (VIF > 5)-reduced Generalized Linear Model, initial and tuned Random Forest and XGBoost models, and the conterminous U.S. GLM results from Xia et al. (2024). To keep observations from the same study from appearing in both training and validation splits, hyperparameter tuning and primary model evaluation use 5-fold GroupKFold grouped by Study No., alongside 5-fold GroupKFold grouped by Ecosystem Services Market Consortium (ESMC) region to test spatial generalization. Out-of-study predictive uncertainty is quantified using Random Forest ensemble spread (5th–95th tree percentiles), split-conformal 90% prediction intervals, and stratified error analysis by ESMC, N input type, Texture group, and emission quartile.

**Control-Corrected Emission Factors ($\log_{10}(\text{EF}_1)$):** Model performance is compared against the IPCC Tier-1 (1.0%) constant default ($0.0$ in $\log_{10}$ space), a mean Dummy baseline, Linear regression, Ridge regression, the VIF-reduced GLM, and initial and tuned Random Forest and XGBoost models. To keep observations in the same study from appearing in both training and validation splits, all cross-validation and hyperparameter tuning use 5-fold GroupKFold grouped by Study No. Out-of-study predictive uncertainty is quantified using Random Forest ensemble spread (5th–95th tree percentiles), split-conformal 90% prediction intervals, and stratified error analysis across ESMC, N input type, Texture group, and $\text{EF}_1$ quartile.

## Setup & Requirements
Python: 3.10+

Required packages: pandas, numpy, scikit-learn, xgboost, statsmodels, matplotlib, openpyxl, jupyter

Install dependencies with: pip install pandas numpy scikit-learn xgboost statsmodels matplotlib openpyxl jupyter

## How to Reproduce
1. Clone the repository and navigate to the project directory: git clone <your-repo-url> cd <your-repo-folder>
2. Verify the dataset is in the repository root as Soil_N2O_Database_2024.xlsx (from Xia et al., 2024, Illinois Data Bank: https://doi.org/10.13012/B2IDB-9808669_V1).
3. Create the output folder if it does not already exist: mkdir -p figures
4. Run the notebook in JupyterLab or Jupyter Notebook: jupyter lab N2O_emissions_project.ipynb
Execute all cells from top to bottom (Kernel -> Restart Kernel and Run All Cells) to reproduce all data filtering, 5-fold GroupKFold cross-validation, hyperparameter tuning, split-conformal uncertainty intervals, stratified error tables, and diagnostic plots saved to figures/.

---

## Dataset
The analysis uses the U.S. agricultural soil $(\text{N}_2\text{O}$) meta-database compiled by Xia et al. (2024), which contains 1,883 treatment-year/measurement season observations across 139 field studies published between 1990 and 2020.

### Filtering & Target Definitions
1. Fertilized Monthly $(\text{N}_2\text{O}$) (n = 1,211):
   - Filtered to fertilized treatments with non-null measurement duration (months, n = 1,224), computing monthly N2O = Cumulative N2O (kg N/ha) / months.
   - Restricted to strictly positive fluxes (monthly N2O > 0, n = 1,211) and transformed to log10(monthly N2O).
2. Control-Corrected Emission Factor (EF1, n = 794):
   - Uses EF1 (%) corrected by control (n = 852 non-null rows within the fertilized subset).
   - Restricted to strictly positive values (EF1 > 0, n = 794) and transformed to log10(EF1).

### Predictors
- Continuous/Numerical (12): Total N (kg N/ha), Topsoil SOC content (g/kg), Topsoil pH, BD (g/cm3), Clay (%), Sand (%), prcp for measured period (mm), Annual prcp (mm), temp for measured period (C), Annual temp (C), EL (elevation), SL (slope). Transformation: Standardized using StandardScaler() inside a ColumnTransformer fit strictly on each training fold to prevent data leakage.
- Categorical (9): N input type, Till group, Irr, Tile drain, N2O reducing practice, Crop measured for the period, ESMC, Text group, Drain class. Encoding: One-hot encoded using OneHotEncoder(handle_unknown="ignore", sparse_output=False) inside the ColumnTransformer (fit on training folds only).
- VIF-Reduced GLM Subset (17): Iterative removal of covariates with VIF > 5 which drops 4 covariates: Crop measured for the period, ESMC, Text group, and Drain class. The GLM pipeline uses OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False) to avoid dummy-variable multicollinearity.

---
## Analysis

### Observed vs. Predicted Diagnostics (5-Fold GroupKFold Out-of-Fold)
- **Methodology:** Pooled out-of-fold predictions are generated for the tuned XGBoost and tuned Random Forest models using cross_val_predict with 5-fold GroupKFold grouped by study number. These out-of-fold predictions are scored using pooled R^2 and RMSE and plotted against observed values in log10 space alongside a 1:1 reference line to diagnose systematic bias and compression toward the mean.
- **$\log_{10}(\text{Monthly N}_2\text{O})$:** Pooled out-of-fold predictions achieve $R^2 = 0.21$ ($\text{RMSE} = 0.44\ \log_{10}$) for Tuned XGBoost and $R^2 = 0.19$ ($\text{RMSE} = 0.45\ \log_{10}$) for Tuned Random Forest. Both models track the 1:1 line across the bulk of observations but pull predictions toward the middle, overpredicting very low fluxes and underpredicting high-emission spikes.
- **$\log_{10}(\text{EF}_1)$:** Pooled out-of-fold predictions achieve $R^2 = 0.15$ ($\text{RMSE} = 0.59\ \log_{10}$) for Tuned Random Forest and $R^2 = 0.14$ ($\text{RMSE} = 0.59\ \log_{10}$) for Tuned XGBoost. Predictions show similar trends of pulling predictions toward the middle. This illustrates that the constant IPCC Tier-1 $1.0\%$ default ($\log_{10} = 0.0$) overpredicts most observations.

### Feature Importance vs. Out-of-Fold Permutation Importance
- **Methodology:** Built-in feature importance (impurity reduction for Random Forest; normalized gain for XGBoost) measures how strongly encoded features drive splits during training. 5-fold GroupKFold permutation importance (n_repeats=10) measures the mean decrease in out-of-study validation $R^2$ when each original predictor is shuffled on held-out studies.
- $\log_{10}(\text{Monthly N}_2\text{O})$ Drivers: For Tuned XGBoost, normalized gain determines that important predictors are prcp for measured period (mm), elevation ('EL'), non-irrigated status ('Irr_N'), Total N (kg N/ha), Sand (%), Soy and Corn Belt region, and Corn crop. Out-of-fold permutation importance determines that the strongest generalizable predictors are prcp for measured period (mm), Total N (kg N/ha), temp for measured period (C), elevation, slope ('SL'), and Crop measured for the period, whereas 'Irr', 'Tile drain', and 'N2O reducing practice' drop to near zero out-of-study.
- $\log_{10}(\text{EF}_1)$ Drivers: Across both Tuned Random Forest and Tuned XGBoost, out-of-fold permutation importance consistently ranks temp for measured period (C), prcp for measured period (mm), and Total N (kg N/ha) as the top three generalizable drivers, with smaller contributions from 'Irr' (Random Forest), slope (XGBoost), N2O reducing practice, and elevation. By contrast, XGBoost training gain places high weight on categorical covariates (Text group, ESMC, Tile drain) that contribute little to out-of-study $R^2$.

### Uncertainty Quantification
- **Methodology:** Within each 5-fold GroupKFold (Study No.) split, I compared raw Random Forest ensemble intervals (5th–95th tree percentiles) against study-grouped split-conformal 90% prediction intervals calibrated on a 20% held-out GroupShuffleSplit subset of each training fold using the 90th percentile of absolute residuals.
- $\log_{10}(\text{Monthly N}_2\text{O})$: Raw Random Forest intervals are too narrow on unseen studies, capturing only 78.6% of true values instead of the target 90%. Study-grouped split-conformal 90% prediction intervals restore calibration to 92.5% coverage for Tuned Random Forest and 92.6% coverage for Tuned XGBoost.
- $\log_{10}(\text{EF}_1)$: Study-grouped split-conformal 90% prediction intervals achieve 92.1% actual coverage for Tuned Random Forest (mean width: 2.191 log10) and 90.3% actual coverage for Tuned XGBoost.


### Stratified Error
- **Methodology:** Out-of-fold predictions and empirical 90% interval coverage are grouped by ESMC region, N input type, Text group, and target quartile to evaluate subgroup sample size, $R^2$, RMSE, MAE, mean bias, and calibration consistency across subgroups.
- $\log_{10}(\text{Monthly N}_2\text{O})$ (Conformal XGBoost): Accuracy and 90% interval coverage are strongest in the Soy and Corn Belt, fine soils, and inorganic N. They are lowest in coarse soils, organic N, and California.
- $\log_{10}(\text{EF}_1)$ (Conformal Random Forest): fine soils, organic N, and the Southern Great Plains show the strongest fit, while conformal calibration keeps coverage near or above $90\%$ across most regions except the Northern Great Plains.

---

## Repository Structure
```text
.
├── N2O_emissions_project.ipynb          # Main analysis, modeling, and plotting notebook
├── Soil_N2O_Database_2024.xlsx        # Xia et al. (2024) U.S. Soil N2O Database
├── figures/                       # Output directory for saved PNGs
└── README.md                      # Reproduction instructions
```