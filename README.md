# House Price Prediction Using Voting Regression

## 1. Project Overview

This project estimates residential sale prices in King County, Washington, using property size, construction quality, location and sale history. A Voting Regressor averages predictions from Random Forest, Gradient Boosting and XGBoost.

On 4,324 test sales, the ensemble achieved **R² of 0.9002** and a **mean absolute error of $64,509**. XGBoost alone produced the lowest prediction errors.

## 2. Problem Statement

Two homes with similar living areas can sell for very different prices. Location, construction grade, waterfront access and renovation history can all influence the estimate. The project examines how well these features predict sale prices and whether averaging three models reduces errors on previously unseen homes.

## 3. Dataset Description

The King County dataset (`kc_house_data.csv`) contains **21,613 sales** of **21,436 distinct properties** from May 2014 to May 2015. The 21 columns contain no missing values or duplicate rows.

The target variable is `price`, the recorded sale price in US dollars.

| Feature | Description |
| --- | --- |
| `id` | Property identifier used to group repeat sales during splitting |
| `date` | Sale date |
| `bedrooms`, `bathrooms`, `floors` | Bedroom, bathroom and floor counts |
| `sqft_living`, `sqft_lot` | Interior living area and total lot area in square feet |
| `sqft_above`, `sqft_basement` | Above-ground and basement living areas |
| `waterfront`, `view` | Waterfront indicator and view rating |
| `condition`, `grade` | Physical condition and construction quality |
| `yr_built`, `yr_renovated` | Construction year and last renovation year, with zero indicating no renovation |
| `zipcode`, `lat`, `long` | ZIP code, latitude and longitude |
| `sqft_living15`, `sqft_lot15` | Living area and lot size benchmarks for nearby homes |

## 4. Concepts Used

- Supervised regression and ensemble learning
- Exploratory data analysis, geographic visualisation and correlation analysis
- Grouped train, validation and test splits
- Date-based feature engineering and log transformations
- One-hot encoding and standardisation
- Model comparison, residual analysis and permutation importance

## 5. Algorithms Used

The notebook compares five regressors. Validation mean absolute error (MAE) determines the ranking shown below.

| Rank | Algorithm | Validation MAE | Included in voting |
| ---: | --- | ---: | :---: |
| 1 | XGBoost | $61,413 | Yes |
| 2 | Gradient Boosting | $65,789 | Yes |
| 3 | Random Forest | $68,668 | Yes |
| 4 | Ridge Regression | $71,084 | No |
| 5 | Decision Tree | $92,402 | No |

The three models specified in the assignment also achieved the lowest validation MAE. Ridge ranked third by RMSE, ahead of Random Forest, because RMSE gives more weight to large errors.

The **Voting Regressor** gives each member equal weight. For example, estimates of $400,000, $430,000 and $460,000 produce a final prediction of $430,000.

## 6. Implementation Workflow

1. Inspect the CSV for missing values, duplicate rows and repeat sales.
2. Split the data by property ID using `GroupShuffleSplit` with random seed 42. All sales of a given home stay in one split. Exclude the ID from the predictors.
3. Explore price and area distributions, median prices by grade and ZIP code, geographic patterns and correlations in the training data.
4. Extract the sale year and month, house age, renovation status and years since renovation.
5. Apply log transformations to skewed area measurements, standardise numeric features and one-hot encode ZIP codes.
6. Train five models on log-transformed prices and convert predictions back to dollars before evaluation.
7. Compare validation errors and refit the three ensemble members on the combined training and validation data.
8. Evaluate on the held-out test set, plot residuals and measure feature importance by shuffling individual inputs.
9. Use the fitted pipeline to estimate the sale price of a sample home.

| Split | Sales | Unique homes |
| --- | ---: | ---: |
| Training | 12,971 | 12,861 |
| Validation | 4,318 | 4,287 |
| Testing | 4,324 | 4,288 |

## 7. Evaluation Metrics

- **MAE** measures the average absolute prediction error in dollars.
- **MSE** averages squared errors and gives larger misses more weight.
- **RMSE** is the square root of MSE, expressed in dollars.
- **R²** measures how much of the variation in sale prices the model explains.

### Test Results

| Model | R² | MAE | MSE (USD²) | RMSE |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.9065 | $63,523 | 13,060,334,823 | $114,282 |
| **Voting Regressor** | **0.9002** | **$64,509** | **13,937,173,224** | **$118,056** |
| Gradient Boosting | 0.8857 | $68,533 | 15,963,868,733 | $126,348 |
| Random Forest | 0.8836 | $68,957 | 16,258,032,830 | $127,507 |
| Median price baseline | −0.0649 | $225,269 | 148,737,130,711 | $385,665 |

Half of the ensemble's estimates were within **$36,483** of the recorded sale price. The largest errors raised the average absolute error to $64,509.

## 8. Tech Stack

| Purpose | Tools |
| --- | --- |
| Programming | Python |
| Data manipulation | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost |
| Development | Google Colab, Jupyter Notebook |

## 9. Installation and Usage

### Google Colab

1. Download [House_Price_Voting_Regression.ipynb](House_Price_Voting_Regression.ipynb) and keep `kc_house_data.csv` on your computer.
2. Open [Google Colab](https://colab.research.google.com/) and select **File → Upload notebook**.
3. Choose the notebook and select **Runtime → Run all**.
4. Upload the CSV when prompted in Section 2. If the file is already in the working directory, the notebook loads it automatically.
5. Review the test results in Section 8 and feature importance in Section 9.

### Local Jupyter Notebook

Place the notebook and dataset in the same folder. Open a terminal in that folder and run the following commands.

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn "scikit-learn>=1.2" xgboost
jupyter notebook House_Price_Voting_Regression.ipynb
```

Run the cells in order.

### Predict a Sample House Price

Section 10 defines a sample property and a `predict_house()` function. The example home has three bedrooms, 2.25 bathrooms and 2,000 square feet of living space in ZIP code 98178. The model estimates **$343,705** for the example sale date of 15 March 2015.

To try another home, edit the `house` dictionary and rerun the cell. Keep the living area equal to the sum of the above-ground and basement areas. The function handles preprocessing automatically.

## 10. Project Structure

Keep these files together in the project folder.

| File | Purpose |
| --- | --- |
| `README.md` | Project overview, results and setup instructions |
| `House_Price_Voting_Regression.ipynb` | Executed notebook with code, charts and sample prediction |
| `kc_house_data.csv` | Input dataset |

## 11. Future Improvements

- Compare equal voting weights with weights chosen on the validation set.
- Test on a later sales period to measure how well the model handles market changes.
- Analyse errors by price range and ZIP code to identify where predictions are less reliable.
- Add prediction intervals to show uncertainty around each estimate.

## 12. Conclusion

The Voting Regressor outperformed Random Forest and Gradient Boosting on the test set. XGBoost alone achieved an RMSE **$3,774 lower** than the ensemble. Permutation importance identified latitude, living area and construction grade as the three most influential inputs.

The evaluation covers unseen properties sold during 2014–2015. Estimating present-day values would require recent sales data and testing on a later period.
