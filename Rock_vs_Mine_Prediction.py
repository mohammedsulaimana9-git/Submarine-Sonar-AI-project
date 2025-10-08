# IMPORTING THE DEPENDENCIES

#used for creating arrays and to perform mathematical operations 
import numpy as np 

#It helps load our data in DataFrame 
import pandas as pd

#means → Get the function from sklearn that helps me divide my data into training and testing parts
from sklearn.model_selection import train_test_split 

#Import the classification model that predicts categories using linear relationships between features.”
from sklearn.linear_model import LogisticRegression 

#This is a function used to check how accurate your model’s predictions are compared to the actual-
#-correct labels.
from sklearn.metrics import accuracy_score

#DATA COLLECTION AND DATA PROCESSING
#loading the dataset into pandas DataFrame

sonar_data = pd.read_csv(r"C:\Users\HP\Desktop\Project 1\Copy of sonar data.csv" , header = None)
print(sonar_data.head())
#To check the size i.e Rows and Columns
print(sonar_data.shape)
#Describe gives statistical measures of the data 
print(sonar_data.describe())
#To check how many examples are there for mines annd rocks
print(sonar_data[60].value_counts())


#SEPERATING DATA AND LABELS 
x= sonar_data.drop(columns= 60 , axis =1)
y = sonar_data[60]

print(x)
print(y)


#SPLITING OUR DATA INTO TRAINING AND TEST DATA 
X_train , X_test , Y_train , Y_test = train_test_split(x,y , test_size=0.1 , stratify =y , random_state=1)
print(x.shape , X_train.shape , X_test.shape)

#MODEL TRAINING - TRAINING THE LOGESTIC REGRESSION MODEL WITH TRAINING DATA 
model = LogisticRegression() #creating a model

model.fit(X_train , Y_train ) #Training it on your data

#MODEL EVALUATION - checking accuracy score on training data

x_train_prediction = model.predict(X_train) #You’re storing all those predicted values after training
#x_train_prediction is a NumPy array containing the model’s predictions for each training example.

#We use these predictions to check how well the model learned by comparing them with the actual labels (Y_train).
training_data_accuracy = accuracy_score(x_train_prediction , Y_train)

#This gives you the percentage of correct predictions the model made on the training data.
print("This is the Training Data accuracy :  ",training_data_accuracy)

#MODEL EVALUATION - checking accuracy score on test data

x_test_predictions = model.predict(X_test) #storing all the predicted values of testing data
test_data_accuracy = accuracy_score(x_test_predictions , Y_test)
print("This is the Test Data accuracy :",test_data_accuracy)


#MAKING A PREDICTIVE SYSTEM 
input_data_1= input("Input the Sonar Data points : ")
input_data = [float(x) for x in input_data_1.split(",")]

#changing the input data into numpy array 
input_data_as_numpy_array = np.asarray(input_data)

#Reshape the numpy array as we are predicting for one instance 
reshaped_array = input_data_as_numpy_array.reshape(1,-1)

#predicting
prediction = model.predict(reshaped_array)
print(prediction)
