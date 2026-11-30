# Movie Review Sentiment Analysis

A Python and Streamlit project that analyzes movie reviews and predicts whether a review is positive or negative.

The project uses TF-IDF for text vectorization and Logistic Regression for classification.

## Features

- Analyze a single movie review
- Display model confidence and sentiment probabilities
- Upload a CSV file for batch predictions
- Download the batch prediction results
- View dataset statistics and sentiment distribution
- View model evaluation metrics

## Technologies

- Python
- Pandas
- Scikit-learn
- Streamlit
- TF-IDF
- Logistic Regression

## Project Structure

```text
Sentiment-analysis/
|-- app.py
|-- train_model.py
|-- README.md
|-- Data/
|   `-- reviews.csv
`-- Models/
    |-- sentiment_model.pkl
    `-- metrics.json
```

## Dataset

The dataset is stored at `Data/reviews.csv` and must contain these columns:

| Column | Description |
|---|---|
| `review` | Movie review text |
| `sentiment` | Sentiment label, such as `positive` or `negative` |

The current dataset contains 210 reviews.

## Installation

From the project directory, create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install pandas scikit-learn streamlit
```

## Train the Model

Run the training script before starting the web application:

```powershell
python train_model.py
```

This script:

1. Loads `Data/reviews.csv`
2. Removes rows with missing review or sentiment values
3. Splits the data into 80% training and 20% testing data
4. Creates a TF-IDF and Logistic Regression pipeline
5. Saves the trained model to `Models/sentiment_model.pkl`
6. Saves evaluation metrics to `Models/metrics.json`

## Run the Streamlit Application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Model Results

The current model metrics are:

- Total reviews: 210
- Training reviews: 168
- Testing reviews: 42
- Test accuracy: 57.14%

These results are based on the current dataset and split. Accuracy may vary if the dataset is changed or retrained.

## Batch CSV Format

For batch predictions, upload a CSV file with a `review` column:

```csv
review
"This movie was amazing"
"The acting was terrible"
```

The application adds a `predicted_sentiment` column and allows the results to be downloaded.

## Notes

- This is an educational NLP project.
- Predictions may be incorrect for reviews outside the training data.
- Re-run `train_model.py` after changing or updating `Data/reviews.csv`.
