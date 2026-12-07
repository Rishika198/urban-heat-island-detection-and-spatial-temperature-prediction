# Urban Heat Island Mapping and Land Surface Temperature Prediction

A geospatial machine learning and deep learning project for analysing **Urban Heat Island (UHI) patterns** and predicting **Land Surface Temperature (LST)** across **Bhubaneswar, Odisha, India**. The notebook combines satellite-derived environmental indices, regression models, CNN-based spatial prediction and GeoTIFF map generation to study temperature patterns across 2023 and 2024.

## Project at a Glance

- **Study area:** Bhubaneswar, Odisha, India
- **Analysis period:** 2023–2024
- **2024 tabular dataset:** 50,076 records
- **Raster input:** 4 bands — NDVI, NDBI, NDWI and LST
- **Models:** Random Forest Regression and Convolutional Neural Network (CNN)
- **Spatial CNN input:** 11 × 11 patches with 3 input channels
- **Main outputs:** Predicted LST maps, relative UHI maps and a 2023–2024 LST change map in GeoTIFF format

## Problem Statement

Urban development changes the distribution of vegetation, built-up surfaces and water. These land-surface characteristics are associated with differences in surface temperature and can contribute to localised urban heat patterns.

This project uses satellite-derived indices and machine learning to estimate land surface temperature, calculate relative temperature anomalies and create spatial outputs that help examine these patterns over time.

## Objectives

1. Study the relationship between land-surface characteristics and LST.
2. Use NDVI, NDBI and NDWI as predictors for LST estimation.
3. Train and evaluate a Random Forest regression baseline.
4. Build a CNN that uses neighbouring pixels to learn local spatial patterns.
5. Generate predicted LST and relative UHI maps for 2023 and 2024.
6. Compare model performance and examine mapped temperature changes between the two years.

## Data and Features

### Tabular dataset

The notebook loads `Bhubaneswar_ML_Dataset_2024.csv`, containing **50,076 records**. The four columns selected for modelling are:

| Variable | Role | Description |
|---|---|---|
| NDVI | Input feature | Normalized Difference Vegetation Index; indicates vegetation |
| NDBI | Input feature | Normalized Difference Built-up Index; helps represent built-up surfaces |
| NDWI | Input feature | Normalized Difference Water Index; indicates water-related features |
| LST_Celsius | Target | Land Surface Temperature in degrees Celsius |

The notebook reports no missing values in these four selected columns.

### Raster data

The notebook also reads four-band research rasters for 2023 and 2024 using Rasterio. The band order used in the code is:

1. NDVI
2. NDBI
3. NDWI
4. LST

The displayed raster dimensions are **744 rows × 633 columns**. The notebook expects the raster inputs to be available as:

- `Bhubaneswar_Research_Raster_2023.tif`
- `Bhubaneswar_Research_Raster_2024.tif`

**Data availability:** The uploaded repository ZIP contains the notebook and README, not the CSV or raster input files. These inputs must be obtained separately and placed in the expected working location before running the relevant notebook cells. The notebook does not document a definitive satellite-data download URL or provider, so one is not claimed here.

## Methodology

### 1. Data preparation

- Load the 2024 CSV dataset with Pandas.
- Select NDVI, NDBI and NDWI as input features and `LST_Celsius` as the prediction target.
- Inspect missing values and descriptive statistics.
- Split the tabular data into training and testing sets using an 80:20 split and `random_state=42`.

### 2. Random Forest Regression

A `RandomForestRegressor` is trained with **100 estimators**, `random_state=42` and parallel processing (`n_jobs=-1`). The model uses NDVI, NDBI and NDWI to estimate LST.

### 3. CNN-based spatial prediction

The notebook builds a CNN using local raster patches:

- Extract the three feature bands (NDVI, NDBI and NDWI).
- Create **11 × 11 × 3** patches around valid pixel locations.
- Use up to 10,000 patches for the CNN training experiment.
- Split the patch samples into training and testing groups; the later clean pipeline uses `GroupShuffleSplit` with an 80:20 split and spatial groups based on pixel locations.
- Normalize input channels using statistics calculated from the training data.
- Train a Sequential CNN with two convolutional layers (32 and 64 filters), max-pooling, a 64-unit dense layer, dropout (0.2) and a single-value output layer.

The main clean training run uses the Adam optimizer, mean squared error loss, MAE as a training metric, 20 epochs and a batch size of 32.

### 4. LST and UHI map generation

- Apply the trained CNN to valid raster patches to estimate LST across the study area.
- Reconstruct the predictions in their original raster positions.
- Calculate relative UHI as the difference between predicted pixel LST and the mean predicted LST for the raster:

  `Relative UHI = Predicted LST − Mean Predicted LST`

- Export predicted LST and relative UHI layers as GeoTIFF files.
- Compare 2023 and 2024 predictions and generate an LST change raster.

In this project, the UHI layer represents a **relative LST anomaly** around the study-area mean; it is not an independently measured near-surface air-temperature difference.

## Model Performance

The notebook's main model-comparison output reports the following evaluation metrics:

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Random Forest Regression | 0.919 | 1.181 | 0.627 |
| CNN | **0.821** | **1.055** | **0.720** |

The metrics are interpreted as follows:

- **MAE:** average absolute difference between predicted and observed LST.
- **RMSE:** prediction error metric that penalizes larger errors more strongly.
- **R²:** proportion of target-value variation explained by the model.

In the notebook's main comparison run, the CNN has lower MAE and RMSE and a higher R² than the Random Forest baseline.

**Reproducibility note:** The notebook contains several iterative CNN experiments. A later rerun records different CNN metrics (MAE 1.404 °C, RMSE 1.708 °C and R² 0.160). Results therefore depend on which training run and saved model are used. The table above is the earlier, explicitly labelled `RANDOM FOREST vs CNN` comparison; do not treat it as a guarantee that every rerun will reproduce the same scores.

## 2023–2024 Spatial Analysis

The notebook generates outputs for both years, including:

- CNN-predicted LST maps for 2023 and 2024.
- Relative UHI maps for 2023 and 2024.
- An LST change map calculated as `2024 predicted LST − 2023 predicted LST`.
- A comparison figure for mean predicted LST and relative UHI patterns.

The notebook contains multiple iterations of the year-to-year summary calculations, so this README does not select one set of conflicting summary constants as a definitive project-wide result. The generated GeoTIFF outputs should be used as the spatial artifacts for inspection.

## Technology Stack

| Technology / Library | Usage in the project |
|---|---|
| Python | Main programming language |
| Pandas | Loading and handling tabular data |
| NumPy | Numerical operations, patch creation and raster calculations |
| Scikit-learn | Train/test splitting, Random Forest and evaluation metrics |
| TensorFlow / Keras | CNN model construction and training |
| Rasterio | Reading and writing geospatial raster / GeoTIFF files |
| Matplotlib | Visualising model performance and spatial results |
| Google Colab | Notebook execution environment and Google Drive backup workflow |

## Repository Structure

The uploaded ZIP currently contains:

```text
urban_heat_mapping-main/
├── DeepLearning.ipynb
└── README.md
```

The notebook refers to additional CSV, GeoTIFF, model and figure files that are created or loaded during execution. They are not included in the uploaded ZIP itself.

## How to Run

The notebook is written for a Google Colab-style environment and uses paths under `/content/`.

### Option 1: Run in Google Colab

1. Upload `DeepLearning.ipynb` to Google Colab or open it from the GitHub repository.
2. Upload the required CSV and raster input files to the Colab runtime, using the filenames expected in the notebook.
3. Run the notebook cells in order. Some later cells repeat or refine earlier experiments; use the clean CNN preparation/training and evaluation sequence when reproducing the main CNN comparison.
4. Review the generated metrics, plots and GeoTIFF outputs.

### Option 2: Install dependencies locally

Create and activate a virtual environment, then install the main libraries:

```bash
pip install numpy pandas matplotlib scikit-learn rasterio tensorflow jupyter
```

Start Jupyter:

```bash
jupyter notebook DeepLearning.ipynb
```

Update the `/content/...` file paths in the notebook for your local environment and make sure all required input files are available before running the cells.

## Main Outputs Referenced in the Notebook

The notebook creates or expects outputs with names including:

```text
Bhubaneswar_CNN_Predicted_LST_2023.tif
Bhubaneswar_CNN_Predicted_LST_2024.tif
Bhubaneswar_CNN_UHI_2023.tif
Bhubaneswar_CNN_UHI_2024.tif
Bhubaneswar_CNN_LST_Change_2023_2024.tif
Bhubaneswar_Final_Results.csv
Figure_1_Mean_LST_2023_2024.png
Figure_2_CNN_vs_RF.png
Figure_3_CNN_UHI_2023_2024.png
```

These are notebook-generated outputs; they are not all present in the uploaded repository ZIP.

## Limitations and Future Work

- Add the original satellite-data source, acquisition details, preprocessing steps and attribution so the analysis can be reproduced independently.
- Include the CSV and raster inputs, or provide clear download instructions and a data directory structure.
- Consolidate the notebook's repeated experimental cells into one clean end-to-end pipeline.
- Re-run the final model from a clean runtime and retain one consistent set of evaluation metrics and year-to-year summary statistics.
- Add map previews and actual generated output files to the repository.
- Validate the models on additional dates or locations to test how well they generalise.

## Project

**Urban Heat Island Mapping and Land Surface Temperature Prediction**


