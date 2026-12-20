# Walking Route Time Prediction

## Project Overview

This project predicts walking time for a selected route in Abbottabad using machine learning. The prediction is based on the time of day and crowd level.

**Course:** DSC293 – Pakistan Field Capstone  
**Domain:** Transport  
**Developed by:** Qurat-ul-Ain Zahra

## Objectives

- Estimate walking time for a selected route.
- Analyze the relationship between crowd levels and walking time.
- Compare walking times during different periods of the day.
- Train and evaluate three regression models.
- Develop an interactive prediction dashboard.

## Dataset

The dataset contains 60 synthetic walking observations covering three weeks, based on reported walking durations.

| Column | Description |
|---|---|
| date | Date of observation |
| route_code | Selected route identifier |
| slot | Time of day |
| elapsed_min | Walking duration in minutes |
| crowd_band | Low, Medium or High crowd level |

## Methodology

1. Data collection and synthetic data generation
2. Data inspection and cleaning
3. Exploratory Data Analysis
4. One-hot encoding
5. 80/20 train-test split
6. Model training
7. Model evaluation and comparison
8. Streamlit dashboard development

## Machine Learning Models

- Linear Regression
- Decision Tree Regression
- Random Forest Regression

## Results

| Statistic | Value |
|---|---:|
| Total observations | 60 |
| Average walking time | 6.31 minutes |
| Minimum walking time | 5.08 minutes |
| Maximum walking time | 7.28 minutes |

Linear Regression achieved the lowest RMSE of approximately 0.414 minutes on the synthetic test dataset.

## Dashboard Features

- Project overview
- Walking time prediction
- Interactive model selection
- Data analysis and visualizations
- Model performance comparison
- Dataset preview and download

## Technologies Used

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook, Streamlit and Joblib.

## How to Run

Install the required libraries:

`pip install -r requirements.txt`

Run the dashboard:

`streamlit run app.py`

## Limitations

The dataset is small and synthetic. The models are limited to one selected route, and their real-world prediction accuracy has not been independently validated.

## Conclusion

The project demonstrates how machine learning can estimate walking time using time-of-day and crowd-level information. Linear Regression performed best among the three evaluated models on the synthetic test dataset.
