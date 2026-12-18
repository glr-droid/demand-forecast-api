# Product Demand Forecast API

Assignment #2: Deploying the demand forecast model from Assignment #1.

This API predicts how many units of a product (SKU) will be sold in the next 3 months based on its sales history.
The purpose of this model is to support inventory planning by estimating demand per product.

The model was developed and trained in Assignment #1 with the Online Retail II dataset (UCI), which is a dataset with real data containing the transactions of an online retailer between December 2009 and December 2011. Transformations were done during Assignment 1 so that each row of the training data is one product, with features calculated from its sales before a cutoff date (September 1, 2011). 
The target (output) is the number of units sold in the following 3 months (September to November 2011).

The final model is a Gradient Boosting pipeline that includes the preprocessing steps (missing values, capping of extreme values with a custom Winsorizer and scaling) and a log transformation of the target to reduce the effect of products with very high sales.

**Live API hyperlink:** https://demand-forecast-api-vw1t.onrender.com/docs



## 1. How to use the live API

For security purposes and best practices, I have set up an API key to be able to run the model. The key is included in the assignment submission under the comments and as a separate document as well.

To run the model please follow below steps:

1. Click on https://demand-forecast-api-vw1t.onrender.com/docs
2. Click **Authorize** button (top right corner) >  paste the API key and click **Authorize**  > and **Close**. 
3. Open the **POST /predict** dropdown > click on the **Try it out** button > On the edit value section paste the sample input (from below section 4), to run > click **Execute**.

** Please note that the API is hosted on Render's free plan, so the first request after a period without use can take up to 1 minute.



## 2. API Endpoints

- The main endpoint is **POST /predict**, which returns the predicted units for the next 3 months and requires the API key.

-  **/health**, which shows if the API is running and the model is loaded.


## 3. Input features Description (from Assignment 1)

The model uses the following features to make predictions. The valid values for each feature are shown in parentheses:

- **units_last_1m** – Units sold in the last month (can take values of 0 or more)
- **units_last_3m** – Units sold in the last 3 months (can take values of 0 or more)
- **units_last_6m** – Units sold in the last 6 months (can take values of 0 or more)
- **units_same_q_last_year** – Units sold in the same quarter last year (can take values of 0 or more, or empty for new products)
- **n_orders_3m** – Number of orders in the last 3 months (can take values of 0 or more)
- **n_customers_3m** – Number of customers in the last 3 months (can take values of 0 or more)
- **avg_qty_per_line_3m** – Average quantity per order line in the last 3 months (can take values of 0 or more)
- **price** – Median price in GBP (can take values of more than 0)
- **product_age_days** – Days since the first sale (can take values of 0 or more)
- **days_since_last_sale** – Days since the last sale (can take values of 0 or more)
- **return_rate** – Cancelled units divided by sold units (can take values between 0 and 1)

## 4. Sample input and output to try out the API

Example with product 21218: Please copy and paste below input, to follow the steps from Section 1 above (1. How to use the live API)

**Input**

```json
{
  "units_last_1m": 235,
  "units_last_3m": 474,
  "units_last_6m": 1135,
  "units_same_q_last_year": 561,
  "n_orders_3m": 84,
  "n_customers_3m": 37,
  "avg_qty_per_line_3m": 5.690476190476191,
  "price": 3.75,
  "product_age_days": 638,
  "days_since_last_sale": 0,
  "return_rate": 0.011181434599156118
}
```
You should get below output:  (please note that if you dont do the authorize  from section 1, you will get an error, thank you)

**Output**

```json
{
  "predicted_units_next_3m": 507.2,
  "warnings": []
}
```

`units_same_q_last_year` can be left empty (`null`) for new products with no sales in the same quarter of the previous year.



## 5. Validating that the cloud API gives the same results as the Assignment #1 notebook


The API gives the same predictions as the Assignment #1 notebook for the below 3 example products:

- **Product 90116** – Notebook output: 8.4, API output: 8.4 
- **Product 22133** – Notebook output: 111.2, API output: 111.2 
- **Product 21218** – Notebook output: 507.2, API output: 507.2 

This was checked in `model_check.ipynb`, in the tests and in the live API.

The inputs below can be used to try out the scenarios in the API **POST /predict** to get the same results.

**Product 90116** (expected prediction: 8.4)

```json
{
  "units_last_1m": 3,
  "units_last_3m": 18,
  "units_last_6m": 28,
  "units_same_q_last_year": 17,
  "n_orders_3m": 15,
  "n_customers_3m": 1,
  "avg_qty_per_line_3m": 1.2,
  "price": 2.46,
  "product_age_days": 575,
  "days_since_last_sale": 1,
  "return_rate": 0.0
}
```

**Product 22133** (expected prediction: 111.2)

```json
{
  "units_last_1m": 6,
  "units_last_3m": 80,
  "units_last_6m": 321,
  "units_same_q_last_year": 569,
  "n_orders_3m": 20,
  "n_customers_3m": 5,
  "avg_qty_per_line_3m": 4.0,
  "price": 1.63,
  "product_age_days": 638,
  "days_since_last_sale": 0,
  "return_rate": 0.005449591280653951
}
```

**Product 21218** (expected prediction: 507.2): same input as the example in section 4.

## 6. API Deployment approach

These were the steps followed to deploy the API live in the cloud:

**Step 1 – Saving the model:**  The trained model from Assignment 1 was saved as a file (`models/demand_model.pkl`) using `joblib`. This allowed the model to be used again without training it each time. The model uses two custom steps created in Assignment 1: `Winsorizer`, which caps extreme values, and `expm1_clip`, which converts the predictions back to units. The saved model file does not include the code of these steps, so they were copied into `app/model_utils.py` to be able to load the model.

**Step 2 – Building the API:** the API was built with FastAPI. FastAPI checks that the input has the right format and automatically creates the `/docs` webpage, so the API could be tested from the browser. The model is loaded once when the API starts, so each prediction is fast.

**Step 3 – Using the same library versions:** `requirements.txt` lists the exact library versions used to train the model in Assignment #1. Models saved with scikit-learn should be loaded with the same version used to save them, so fixing the versions keeps the predictions stable and the same as in Assignment #1.

**Step 4 – Packaging with Docker:** creating a `Dockerfile` to put everything the API needs (Python, the libraries, the code and the model) in one package (container). So that the API works the same way on a pc and in the cloud.

**Step 5 – Publishing in the cloud:** the code was uploaded to GitHub and connected to Render cloud platform (using the free plan) to build the container and give the API a public link.

**Step 6 – Automatic updates:** Render's Auto-Deploy option was kept on, so every time a change was uploaded to GitHub, the API would be updated automatically. If a new version had a problem, the previous version can be restored with the rollback option.

**Step 7 – Security:** an API key was set up to improve the security of the API, so only people with the key can use the model. The key is saved in Render and not in the code, so it is not visible in GitHub. Render also uses HTTPS, which protects the data sent to the API.

**Step 8 – Scalability:** each request to the API is independent, so if more users needed it, more copies of the API could run at the same time. This option is available on Render's paid plans.


## 7. Input validation and errors

The API checks the input before making a prediction:

- **Data type errors:** text instead of a number, or a missing field, is rejected.
- **Valid values check:** negative sales, a price of 0 or a return rate above 1 are rejected.
- **Business rules:** combinations that never happened in the Assignment #1 data are rejected, for example more customers than orders.
- **Unusual values:** values above the maximum seen in training (for example, 50,000 units in one month) still get a prediction, but with a warning. These values are not rejected because some of them could be real, for example a large wholesale order.

The following response codes were implemented to show if a request was successful or to identify the error:

- **200** – Prediction completed.
- **401** – Missing or wrong API key.
- **422** – Invalid input. The message explains which field is wrong.
- **500** – Unexpected error during the prediction.
- **503** – The model is not available.

Example of an invalid input (`"units_last_1m": -500`, negative sales):

```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "units_last_1m"],
      "msg": "Input should be greater than or equal to 0",
      "input": -500
    }
  ]
}
```

The message shows which field is wrong (`units_last_1m`) and why.

## 8. Tests to validate that the API works correctly

Automated tests were created in `tests/test_api.py` to check that the API works correctly. The tests are not needed to run the API, they were used to check that nothing breaks after a change in the code. They run with the command `pytest`, and have already validated that all 16 tests pass. The tests check that:

- The model loads correctly.
- The 3 example products give the same predictions as Assignment #1.
- The `/health` and `/predict` endpoints respond correctly.
- The Invalid inputs are rejected (negative values, a price of 0, text instead of a number, missing fields and more customers than orders)
- Very high values get a prediction with a warning.
- Requests without the API key are rejected.


## 9. Instructions to Run the API locally


The steps below can be used to run the API on a local computer, instead of using the Render link to run it in the cloud. Python 3.13 is required to run it locally.

```bash
# 1. Download the project from GitHub
git clone https://github.com/glr-droid/demand-forecast-api.git
cd demand-forecast-api

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install the libraries
pip install -r requirements-dev.txt

# 4. (Optional) Run the tests
pytest -v

# 5. Start the API
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs in the browser.

note: the API key is not needed when running locally.


## 10. Assignment 2 - Project structure

Below are the location and description of each file in the project:

- **app/** – Contains the files with the code of the API
  - **main.py** – Creates the API, its endpoints and the API key check, and handles the errors
  - **model_utils.py** – Loads the saved model from Assignment #1 and lists the features it needs
  - **schemas.py** – Checks that the input is valid before making a prediction
- **models/** – Contains the saved model and the sample data
  - **demand_model.pkl** – The trained model saved at the end of Assignment #1
  - **example_predictions.csv** – 3 example products with their predictions from Assignment #1, used to check that the API gives the same results
- **tests/** – Contains the automated tests
  - **test_api.py** – Tests that check that the API works correctly after any change in the code
- **model_check.ipynb** – Notebook that checks that the saved model gives the same predictions as Assignment #1
- **Dockerfile** – Instructions to build the container that Render uses to run the API in the cloud
- **requirements.txt** – List of libraries, with their exact versions, needed to run the API
- **requirements-dev.txt** – List of additional libraries needed to run the tests


