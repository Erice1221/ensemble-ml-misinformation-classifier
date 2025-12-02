import pandas as pd
import re
import os
import csv
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, render_template, redirect, url_for


fake_articles = pd.read_csv("fakeNews_dataset.csv")
real_articles = pd.read_csv("realNews_dataset.csv")

combined_db = pd.concat([fake_articles,real_articles],axis = 0)
combined_db=combined_db.drop(["title"],axis = 1)


combined_db = combined_db.sample(frac=1)
combined_db.reset_index(inplace=True)



combined_db["text"] = combined_db["text"].str.lower().str.replace(r'[^\w\s]', ' ', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip()

X = combined_db["text"]
Y = combined_db["label"]
X_train,X_temp,Y_train,Y_temp = train_test_split(X,Y,test_size=0.25)

vectorization = TfidfVectorizer()
vector = vectorization.fit_transform(X_train)
vector_test = vectorization.transform(X_temp)

log_ml = LogisticRegression()
decision_ml = DecisionTreeClassifier()
rforest_ml = RandomForestClassifier()

log_ml.fit(vector,Y_train)
print(classification_report(Y_temp,log_ml.predict(vector_test)))

decision_ml.fit(vector,Y_train)
print(classification_report(Y_temp,decision_ml.predict(vector_test)))

rforest_ml.fit(vector,Y_train)
print(classification_report(Y_temp,rforest_ml.predict(vector_test)))

FEEDBACK_FILE = "user_feedback.csv"
if not os.path.exists(FEEDBACK_FILE):
    with open(FEEDBACK_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'model_prediction', 'corrected_label'])

app = Flask(__name__)

feature_names = vectorization.get_feature_names_out()
log_coefficients = log_ml.coef_[0]
word_coeff_mapping = dict(zip(feature_names, log_coefficients))


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    data = ""
    feedback_submitted = request.args.get('feedback_submitted', False)
    main_confidence = 0
    log_prob_fake = 0
    dt_prob_fake = 0
    rf_prob_fake = 0
    top_fake_words = []
    top_real_words = []
    
    if request.method == 'POST':
        data = request.form.get('news_text', '')
        if data and len(data.split()) >= 30:
            processed_data = data.lower()
            processed_data = re.sub(r'[^\w\s]', ' ', processed_data)
            processed_data = re.sub(r'\s+', ' ', processed_data).strip()
            vector_input = vectorization.transform([processed_data])
            
            log_out = log_ml.predict(vector_input)[0]
            decision_out = decision_ml.predict(vector_input)[0]
            rforest_out = rforest_ml.predict(vector_input)[0]

            log_prob_fake = log_ml.predict_proba(vector_input)[0][1]
            dt_prob_fake = decision_ml.predict_proba(vector_input)[0][1]
            rf_prob_fake = rforest_ml.predict_proba(vector_input)[0][1]

            most_freq = {1: 0, 0: 0}
            most_freq[log_out] += 1
            most_freq[decision_out] += 1
            most_freq[rforest_out] += 1
            
            result_label = 1 if most_freq[1] > most_freq[0] else 0

            avg_prob_fake = (log_prob_fake + dt_prob_fake + rf_prob_fake) / 3.0
            if result_label == 1: 
                result = "FAKE: Most likely Fake News"
                main_confidence = avg_prob_fake * 100
            else: 
                result = "REAL: Most likely Real News"
                main_confidence = (1.0 - avg_prob_fake) * 100
                
            present_features_indices = vector_input.indices
            present_feature_names = [feature_names[i] for i in present_features_indices]
            present_coeffs = {name: word_coeff_mapping.get(name, 0) for name in present_feature_names}
            
            sorted_present_coeffs = sorted(present_coeffs.items(), key=lambda item: item[1])
            
            top_real_words = [word for word, coeff in sorted_present_coeffs[:5] if coeff < 0]
            top_fake_words = [word for word, coeff in sorted_present_coeffs[-5:][::-1] if coeff > 0]

        elif data: 
             pass 
    
    return render_template(
        'index.html', 
        result=result, 
        news_text=data, 
        feedback_submitted=feedback_submitted,
        main_confidence=main_confidence,
        log_prob_fake=log_prob_fake,
        dt_prob_fake=dt_prob_fake,
        rf_prob_fake=rf_prob_fake,
        top_fake_words=top_fake_words,
        top_real_words=top_real_words
    )

@app.route('/feedback', methods=['POST'])
def feedback():
    text = request.form.get('text', '')
    prediction = request.form.get('prediction', '')
    is_incorrect = request.form.get('is_incorrect', '0')
    

    if 'FAKE' in prediction:
        model_label = 1 
    else:
        model_label=0


    if is_incorrect == '1':

        corrected_label = 1 - model_label  
    else: 
        corrected_label=model_label

    with open(FEEDBACK_FILE, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            text[:500],
            prediction,
            corrected_label
        ])
    
    return redirect(url_for('index', feedback_submitted=True))

if __name__ == '__main__':
    app.run(debug=True)