#import the libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

#create the dataset
data ={
    'message': [
        'Congratulations! you won the lottery',
        'Claim your free reward now',
        'Limited offer click now',
        'Win cash prizes today',
        'Exclusive deal just for you',
        'Hurray! click here',
        'Free entry in a contest',
        'Urgent! claim your prize',

        'Come to class today',
        'Can we meet tomorrow',
        'Project submission is tomorrow',
        'I am going to temple today',
        'Call me when you reach home',
        'Let us discuss the assignment',
        'Are you coming to college',
        'Meet me after lunch'

    ],
    'label': [
        'spam',
        'spam',
        'spam',
        'spam',
        'spam',
        'spam',
        'spam',
        'spam',

        'ham',
        'ham',
        'ham',
        'ham',
        'ham',
        'ham',
        'ham',
        'ham'
    ]
}
#convert into dataframe
df=pd.DataFrame(data)
print("dataset")
print(df)

#seperate input and output
X=df['message']
y=df['label']

#convert text into numerical form
vectorizer=TfidfVectorizer()
X_vectorized= vectorizer.fit_transform(X)

#split dataset into training and testing
X_train,X_test,y_train,y_test=train_test_split(X_vectorized,y,test_size=0.2,random_state=42)

#train naive bayes model
model=MultinomialNB()
model.fit(X_train,y_train)

#predict on test data
y_pred=model.predict(X_test)
print(y_pred)

#check the accurancy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

#predict the new message
new_message=["Congratulations! Claim your free cash reward now"]

#convert this message into numerical form
new_message_vectorized=vectorizer.transform(new_message)

#predict
prediction=model.predict(new_message_vectorized)
print(prediction[0])