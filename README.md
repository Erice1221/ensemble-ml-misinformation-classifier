# Ensemble Based Machine Learning Misinformation Classifier

"Fake News Detector"
A simple web app that uses ml models to classify news articles as real or fake, with explanations for its predictions. Built with Python/Flask.

## How It Works

The app trains 3 ML models (Logistic Regression, Decision Tree, Random Forest) on a dataset of real and fake news articles. Then, it uses TF-IDF to then convert the text into features, then combines predictions from all models with majority voting.

The app also shows which keywords influenced the prediction, meaning words associated were with fake vs. real news.

## Usage

1. Run the Python file (takes <3 min to train models)
2. Web app is on localhost 5000 (`http://127.0.0.1:5000`)
3. Paste news text (minimum 30 words)
4. Click "Analyze Text" to get results

## Features

- Confidence scores from each model
- Keyword explanations showing why it made the prediction
- User feedback collection for future improvements

## Dataset

Fake/Real News Dataset from Kaggle: [Link](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset/)