import streamlit as st
import joblib
import pandas as pd

spam_model=joblib.load("spam_classifier.pkl")
language_model=joblib.load("lang_det.pkl")
news_model=joblib.load("news_cat.pkl")
review_model=joblib.load("review.pkl")


st.title("LENSE eXpert(NLP Suits)")
tab1,tab2,tab3,tab4=st.tabs(["🤖 Spam Classifier","Language Detection","Food Review Sentiment","News Classification"])
with tab1:
    msg=st.text_input("Enter Msg")
    if st.button("Prediction"):
        pred=spam_model.predict([msg])
        if pred[0]==0:
            st.image("spam.jpeg")
        else:
            st.image("safe_mss.jpeg")

    uploaded_file = st.file_uploader("Choose a file",type=["csv", "txt"])
   
  
    if uploaded_file:
            
        df_spam=pd.read_csv(uploaded_file,header=None,names=['Msg'])
       
        pred=spam_model.predict(df_spam.Msg)
        df_spam.index=range(1,df_spam.shape[0]+1)
        df_spam["Prediction"]=pred
        df_spam["Prediction"]=df_spam["Prediction"].map({0:'Spam',1:'Not Spam'})
        st.dataframe(df_spam)

with tab2:
    msg_lang = st.text_input("Enter text to detect language")
    if st.button("Detect Language"):
        pred_lang = language_model.predict([msg_lang])
        st.write(f"Detected Language: **{pred_lang[0]}**")

    uploaded_file_lang = st.file_uploader("Choose a file for Language Detection", type=["csv", "txt"], key="lang_file")
    if uploaded_file_lang:
        df_lang = pd.read_csv(uploaded_file_lang, header=None, names=['Text'])
        pred_lang = language_model.predict(df_lang.Text)
        df_lang['Language'] = pred_lang
        st.dataframe(df_lang)
   

with tab3:
    msg_review = st.text_input("Enter Review to Analyze Sentiment")
    if st.button("Analyze Sentiment"):
        pred_review = review_model.predict([msg_review])
        sentiment = "Positive" if pred_review[0]==1 else "Negative"
        st.write(f"Review Sentiment: **{sentiment}**")

    uploaded_file_review = st.file_uploader("Choose a file for Sentiment Analysis", type=["csv", "txt"], key="review_file")
    if uploaded_file_review:
        df_review = pd.read_csv(uploaded_file_review, header=None, names=['Review'])
        pred_review = review_model.predict(df_review.Review)
        df_review['Sentiment'] = ['Positive' if p==1 else 'Negative' for p in pred_review]
        st.dataframe(df_review)

with tab4:
    msg_news = st.text_input("Enter News Text to Classify")
    if st.button("Classify News"):
        pred_news = news_model.predict([msg_news])
        st.write(f"News Category: **{pred_news[0]}**")

    uploaded_file_news = st.file_uploader("Choose a file for News Classification", type=["csv", "txt"], key="news_file")
    if uploaded_file_news:
        df_news = pd.read_csv(uploaded_file_news, header=None, names=['News'])
        pred_news = news_model.predict(df_news.News)
        df_news['Category'] = pred_news
        st.dataframe(df_news)



    st.sidebar.image("D:\ml pro1\ml_pro_pic1.jpg")
    with st.sidebar.expander("🧑‍🤝‍🧑 About us"):
        st.write("We are a group of students trying to understand the concept of NLP")
    with st.sidebar.expander("📞 Contact us"):
         st.write("8382983980")
         st.write("asmitay315@gmail.com")
    
