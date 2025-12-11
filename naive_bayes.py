#-------------------------------------------------------------------------
# NAME: Vincent Lee
# FILENAME: naive_bayes.py
# SPECIFICATION: Predict weather data using Naive Bayes model
# FOR: CS 4440 - Assignment #4
# TIME SPENT: 2.5 hours
#-----------------------------------------------------------*/

# Import some libraries to read the data and train model
import csv
from datetime import datetime

from sklearn.naive_bayes import GaussianNB

# Initialize datasets
X_training = []
y_training = []

X_test = []
y_test = []

# 11 classes after discretization
classes = [i for i in range(-22, 40, 6)]

s_values = [0.1, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001, 0.00000001, 0.000000001, 0.0000000001]

# Open the training data file
weather_training = open("weather_training.csv")
training_data = csv.reader(weather_training)
headers = next(training_data)

# Read each row in training data
for row in training_data:
    # Create a new data point and add the timestamp
    data_point = []
    date_parts = row[0].split()
    new_date = datetime.fromisoformat(date_parts[0] + " " + "".join(date_parts[1:]))
    data_point = [new_date.timestamp()]

    # Convert intermediate values to float
    for value in row[1:-1]:
        data_point.append(float(value))
    X_training.append(data_point)

    # Perform discretization for the training class value
    preliminary_value = float(row[-1])
    distances = [abs(preliminary_value - class_value) for class_value in classes]
    nearest_class = classes[distances.index(min(distances))]
    y_training.append(nearest_class)

# Close the training data file
weather_training.close()

# Open the test data file
weather_test = open("weather_test.csv")
test_data = csv.reader(weather_test)
headers = next(test_data)

# Read each row in test data
for row in test_data:
    # Create a new data point and add the timestamp
    data_point = []
    date_parts = row[0].split()
    new_date = datetime.fromisoformat(date_parts[0] + " " + "".join(date_parts[1:]))
    data_point = [new_date.timestamp()]

    # Convert intermediate values to float
    for value in row[1:-1]:
        data_point.append(float(value))
    X_test.append(data_point)

    # Perform discretization for the training class value
    preliminary_value = float(row[-1])
    distances = [abs(preliminary_value - class_value) for class_value in classes]
    nearest_class = classes[distances.index(min(distances))]
    y_test.append(nearest_class)

highest_accuracy = 0
best_parameter = None

# Loop over the hyperparameter value (s)
for smooth_parameter in s_values:

    # Fit the naive_bayes to the data
    clf = GaussianNB(var_smoothing=smooth_parameter)
    clf = clf.fit(X_training, y_training)

    total_samples = 0
    accurate_samples = 0

    # Make a prediction and update totals
    for i, sample in enumerate(X_test):
        temp_prediction = clf.predict([sample])
        actual_value = y_test[i]
        difference = 100*(abs(temp_prediction - actual_value))/actual_value
        if (difference <= 15):
            accurate_samples += 1
        total_samples += 1

    # Update the best accuracy and parameter
    if (total_samples > 0):
        test_accuracy = accurate_samples / total_samples
        if (test_accuracy > highest_accuracy):
            highest_accuracy = test_accuracy
            best_parameter = smooth_parameter

    # Check if calculated accuracy is higher than the previous one
    # If so, update the highest accuracy value and display the highest
    # accuracy together with the KNN hyperparameters
    if (highest_accuracy > 0):
        print("Highest Naive Bayes accuracy so far:", highest_accuracy)
        print("Parameter: s =", best_parameter)
