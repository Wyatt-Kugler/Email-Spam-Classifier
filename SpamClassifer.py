import numpy as np
import pandas as pd
import streamlit as st


from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier
EmailData = pd.read_csv('EmailData.csv')  
#Spam Email/Text Classification
def spam_email_classification():
    features = ['enron', 'ali', 'hanks', 'daren', 'hpl', 'gra', 'nom', 'http', 'ship', 'valid', 'online', 'attached', 'walker', 'click', 'michael', 'volume', 'ect', 'he', 'our', 'original', 'picture', 'questions', 'meter', 'deal', 'self', 'invest', 'houston', 'of', 'mail', 'prescription', 'ii', 'tuesday', 'mo', 'ecom', 'texas', 'accept', 'beginning', 'bob', 'please', 'meds', 'off', 'soft', 'z', 'sitara', 'email', 'land', 'bank', 'thanks', 'gas', 'your', 'friday', 'subject', 'best', 'web', 'williams', 'as', 'statements', 'the', 'neon', 'em', 'now', 'sec', 'las', 'dr', 'products', 'pm', 'april', 'vegas', 'day', 'money', 'q', 'apply', 'any', 'more', 'will', 'del', 'sex', 'update', 'list', 'ic', 'hp', 'cia', 'hotmail', 'over', 'welcome', 'remove', 'name', 'home', 'for', 'agreement', 'drug', 'ten', 'fri', 'ail', 's', 'call', 'take', 'owner', 'contract', 'wanted', 'hou', 'prices', 'or', 'large', 'just', 'i', 'rm', 'resume', 'da', 'come', 'age', 'ml', 'they', 'order', 'sit', 'doc', 'top', 'natural', 'tm', 'hot', 'cheap', 'thank', 'how', 'r', 'have', 'to', 'going', 'ff', 'us', 'ram', 'everyone', 'men', 'most', 're', 'revised', 'public', 'lon', 'change', 'aren', 'hope', 'follow', 'week', 'it', 'al', 'pt', 'fyi', 'nor', 'pictures', 'this', 'yesterday', 'n', 'other', 'world', 'her', 'ask', 'tu', 'here', 'try', 'im', 'would', 'want', 'de', 'le', 'fact', 'last', 'feb', 'wil', 'do', 'ua', 'f', 'u', 'ref', 'log', 'let', 'you', 'much', 'team', 'add', 'el', 'huge', 'x', 'id', 'lease', 'th', 'met', 'information', 'we', 'visit', 'v', 'g', 'right', 'fat', 'act', 'pa', 'up', 'pro', 'help', 'get', 'next', 'bar', 'plan', 'mb', 'c', 'is', 'ti', 'l', 'me', 'ken', 'y', 'ad', 'j', 'liz', 'ut', 'tom', 'p', 'b', 'about', 'art', 'don', 'use', 'se', 'house', 'ur', 'mm', 'ees', 'rr', 'one', 'info', 'pain', 'state', 'h', 't', 'from', 'un', 'an', 'man', 'd', 'alt', 'tri', 'own', 'est', 'ma', 'usa', 'inc', 'some', 'deliver', 'o', 'und', 'sa', 'sheet', 'at', 'net', 'st', 'using', 'able', 'com', 'w', 'pre', 'form', 'ct', 'these', 'car', 'rev', 'dan', 'date', 'count', 'document', 'mar', 'oi', 'll', 'ac', 'may', 'oo', 'site', 'known', 'cal', 'rd', 'eb', 'their', 'red', 'den', 'sp', 'future', 'work', 'en', 'tr', 'la', 'ea', 'mi', 'go', 'mine', 'hr', 'der', 'cc', 'today', 'ex', 'ce', 'no', 'free', 'on', 'ed', 'nd', 'a', 'person', 'be', 'edu', 'format', 'rc', 'mai', 'port', 'manage', 'when', 'address', 'place', 'message', 'po', 've', 'ft', 'na', 'its', 'move', 'co', 'ok', 'am', 'know', 'hi', 'e', 'dy', 'pi', 'iv', 'receive', 'are', 'low', 'ca', 'question', 'et', 'k', 'rate', 'nat', 'and', 'end', 'cost', 'eric', 'should', 'att', 'price', 'xp', 'love', 'what', 'gr', 'per', 'if', 'war', 'm', 'live', 'forward', 'offer', 'in', 'night', 'than', 'dow', 'plant', 'tim']
    X = EmailData[features] 
    y = EmailData.iloc[:, -1]   

    
    #Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    #Preprocessing Pipeline
    pipeline = Pipeline(steps=[
    ('model', XGBClassifier(
        colsample_bytree=0.6,
        learning_rate=0.2,
        max_depth=3,
        n_estimators=200,
        subsample=1.0,
        objective="binary:logistic",
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    ))
])
    
    #Grid Search for Hyperparameter Tuning
    # gridParameters = {
    #     'model__max_depth': [3, 5, 7],
    #     'model__learning_rate': [0.01, 0.1, 0.2],
    #     'model__n_estimators': [50, 100, 200],
    #     'model__subsample': [0.6, 0.8, 1.0],
    #     'model__colsample_bytree': [0.6, 0.8, 1.0]
    # }
    # gridSearch = GridSearchCV(estimator=pipeline, param_grid=gridParameters, scoring='accuracy', cv=3, n_jobs=-1, verbose=1)
    # gridSearch.fit(X_train, y_train)
    # print("Best Parameters:", gridSearch.best_params_)

    #model training
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # confusion_matrix_result = confusion_matrix(y_test, y_pred)
    # print('Confusion Matrix:', confusion_matrix_result)
    

    

    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {(accuracy*100):4f}%')
    # importances = pipeline.named_steps['model'].feature_importances_
    # importanceSeries = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    # featureList = []
    # for i in range(len(importanceSeries)):
    #     if importanceSeries[i] > 0:
    #         print(f'Feature: {importanceSeries.index[i]}, Importance: {importanceSeries[i]:.4f}')
    #         featureList.append(importanceSeries.index[i])
    # print(featureList)
    return pipeline,features

def predict_email_spam(rawEmail, pipeline, features):
    """
    raw_email: str, the new email text
    pipeline: trained sklearn pipeline
    features: list of words used as features in training
    """
    # Count occurrences of each feature word in the new email
    word_counts = {word: rawEmail.lower().count(word) for word in features}
    
    
    df_new = pd.DataFrame([word_counts])
    
    
    pred = pipeline.predict(df_new)
    
    
    prob = pipeline.predict_proba(df_new)[0][1] 
    
    return "SPAM" if pred[0] == 1 else "NOT SPAM", prob


model,features = spam_email_classification()
st.title("Spam Email/Text Classifier")

st.write("Enter the email text below to classify it as SPAM or NOT SPAM.")
emailText = st.text_input("Email Text", "")
if st.button("Classify"):
    if emailText.strip() == "":
        st.write("Please enter some email text.")
    else:
        label, probability = predict_email_spam(emailText, model, features)
        st.write(f"Prediction: {label}, Probability of being SPAM: {probability:.2f}")
