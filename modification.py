
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ------------- Page config -------------
st.set_page_config(page_title="Submarine Sonar AI", page_icon="🛸", layout="wide")
st.title("🚀 Submarine Sonar AI")
st.markdown("Enter 60 sonar features (comma-separated) and get a prediction (Rock / Mine).")

#DATA COLLECTION AND DATA PROCESSING
#loading the dataset into pandas DataFrame

sonar_data = pd.read_csv(r"C:\Users\HP\Desktop\Project 1\Copy of sonar data.csv", header=None)

#Displaying Data set on web page 
st.subheader("Dataset Preview")
st.dataframe(sonar_data)

#DISPLAYING DETAILS 
st.write("shape:" , sonar_data.shape)
#checking how many examples are there in our dataset for mines and rocks
st.subheader("Displaying the value counts of Rocks and Mines in our dataset ")
st.write(sonar_data[60].value_counts())

#SEPERATING FEATURES AND LABELS
x = sonar_data.drop(columns=60 , axis=1)
y = sonar_data[60]

#SPLITTING OUR DATA INTO TRAINING DATA AND TEST DATA 
X_train , X_test , Y_train , Y_test = train_test_split(x,y , test_size =0.2 , stratify=y , random_state=1)

#MODEL TRAINING 
model = LogisticRegression()
model.fit(X_train, Y_train)

#MODEL EVALUATION 
prediction = model.predict(X_train)
#We use these predictions to check how well the model learned by comparing them with the actual labels (Y_train).
checking_training_data_accuracy = accuracy_score(prediction , Y_train)

st.write("MODEL TRAINING ACCURACY " , round(checking_training_data_accuracy*100 , 1) , "%")


#MAKING A PREDICTIVE SYSTEM
st.subheader("Enter 60 sonar values ")
user_input = st.text_input("Please give your input below ")

if user_input:

    try:
        # Split the input string by spaces instead of commas
        input_data = [float(x) for x in user_input.split()]

        #check if exactly 60 values are entered 
        if len(input_data)==60:
            #changing the input data into numpy array
            input_data_as_numpy_array = np.array(input_data).reshape(1,-1)
            #predicting
            predicting = model.predict(input_data_as_numpy_array)
            #Displaying the prediction 
            st.subheader(f"PREDICTION :  {predicting[0]}")

        else:
            st.error(f"please enter 60 values , you entered {len(input_data)}")

    except ValueError:
        st.error("Invalid values , please make sure all values are numeric ")        
    



