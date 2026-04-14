# Smart Indian Retail Analytics Lab

An India-focused Streamlit virtual lab built on a real public retail transactions dataset used for Diwali sales analysis.

## Final project idea

This project is designed to score well in a classroom, viva, or project evaluation because it combines:

- data cleaning
- exploratory data analysis
- rich visual analytics
- interactive filters
- statewise retail tiering
- K-Means customer segmentation
- machine learning prediction
- India-level business insights with statewise comparison

## What are we predicting?

We are predicting whether a transaction is likely to be a **high-value purchase**.

- A transaction is marked high-value if its purchase amount falls in the top 25% of the dataset.
- The model uses customer and transaction attributes like gender, age group, state, zone, occupation, product category, and order count.
- This makes the project easy to explain:
  based on a customer profile, can we identify whether the bill is likely to be in the premium range?

## Why this dataset?

This project uses `data_diwali_sales.csv`, a real India-focused public retail dataset with:

- 11,000+ transactions
- 16 Indian states
- zone information
- age, gender, occupation, marital status
- product category
- order count
- purchase amount

Important note:

- Public customer-level transaction data for chains like D-Mart and Reliance is generally not available.
- That is why this project uses a real public Indian retail dataset instead of synthetic data.
- The dataset is best for **India-level** analysis, so the app now creates **statewise retail tiers** using dataset metrics.

## Main app sections

- Overview
- Visual Analytics
- Statewise Intelligence
- Customer Segments
- Prediction Lab
- Dataset

## Visuals included

- revenue by state
- zone revenue share
- age group and gender patterns
- occupation vs average spend
- product category treemap
- purchase amount distribution
- orders vs amount scatter plot
- zone-category heatmap
- statewise retail tier chart
- state vs state comparison
- K-Means customer cluster plot
- prediction confusion matrix
- feature importance chart

## Files

- `app.py` - main Streamlit app
- `data_diwali_sales.csv` - real dataset used by the app
- `requirements.txt` - packages for deployment

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Cloud

1. Push these files to a GitHub repository.
2. Open Streamlit Cloud.
3. Connect the repo.
4. Set the main file path to `app.py`.
5. Deploy.

## Suggested viva explanation

This project analyzes Indian retail purchase behavior using a real public dataset. First, the data is cleaned and explored with interactive visualizations. Then Indian states are grouped into retail tiers using a combined score based on revenue, average purchase value, and customer reach. After that, customers are segmented using K-Means clustering to identify different shopping groups. Finally, a machine learning model predicts whether a transaction is likely to be high-value. The app is built in Streamlit so teachers can interact with filters and understand the business story clearly.
