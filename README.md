An AI-Driven Framework for Predicting Sleep Quality and Delivering Personalized Recommendations Using Digital Wellbeing and Lifestyle Data.


📌 Project Overview

**AI Sleep Quality Prediction** is an AI-driven web application designed to analyze a user's lifestyle and digital wellbeing habits to predict their overall sleep quality. The system uses Machine Learning algorithms to classify sleep quality into categories such as **Good, Average, or Poor** and provides personalized recommendations to help users improve their sleep habits.

Sleep quality is influenced by several daily lifestyle factors, including stress levels, physical activity, caffeine consumption, sleep duration, and smartphone usage. With the increasing use of digital devices, excessive screen exposure and irregular routines can negatively affect sleep patterns.

This project aims to provide an affordable and accessible **software-based solution** that combines lifestyle data and digital wellbeing information for sleep quality analysis. Unlike traditional sleep monitoring systems that often require medical equipment, wearables, or specialized hardware, this system focuses on easily measurable daily parameters.

The project integrates **Machine Learning, Flask, data analytics, and a web-based user interface** to provide users with meaningful insights into how their daily habits may affect their sleep.

---

 🎯 Problem Statement

Sleep plays an important role in maintaining physical health, mental wellbeing, concentration, and productivity. However, modern lifestyles involving excessive screen time, stress, irregular sleep schedules, and unhealthy daily habits can negatively impact sleep quality.

Existing sleep monitoring solutions often have limitations such as:

* Dependence on expensive medical equipment.
* Requirement of wearable devices or smartwatches.
* Limited accessibility for general users.
* Applications that only track sleep data without providing intelligent recommendations.
* Lack of integration between lifestyle habits and digital wellbeing data.
* Generic recommendations that do not consider individual user behavior.

Therefore, there is a need for an intelligent and affordable system that can analyze daily lifestyle and digital wellbeing patterns and provide personalized insights related to sleep quality.

--------

# 💡 Proposed Solution

The proposed system is an AI-driven web application that collects user lifestyle and digital wellbeing information and processes it using Machine Learning models.

The system follows the following workflow:

1. The user enters lifestyle and wellbeing information.
2. The application validates and preprocesses the data.
3. The processed data is provided to a trained Machine Learning model.
4. The model predicts the user's sleep quality.
5. The system analyzes important factors affecting the prediction.
6. Personalized recommendations are generated.
7. The results are displayed through a user-friendly dashboard.
8. User information and prediction history can be stored in the database.

The primary objective is not only to predict sleep quality but also to help users understand how factors such as stress, physical activity, screen usage, and daily routines may influence their sleep.

---

# ✨ Key Features

* 🤖 AI-based sleep quality prediction
* 📊 Machine Learning-based classification
* 💤 Sleep quality categorization
* 📱 Digital wellbeing analysis
* 🧠 Lifestyle pattern analysis
* 💡 Personalized sleep improvement recommendations
* 🌐 User-friendly web interface
* 📈 Prediction analysis and insights
* 🗄️ User data and prediction history storage
* 🔐 User authentication and secure data handling
* 🔄 Integration of frontend, backend, database, and Machine Learning model

---

# 🏗️ System Architecture

The overall system architecture consists of the following major components:

```text
                ┌─────────────────────┐
                │       User          │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Web Application   │
                │ HTML + CSS + Jinja  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │   Flask Backend     │
                │ Request Processing  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Data Preprocessing  │
                │ Cleaning & Encoding │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Machine Learning    │
                │   Prediction Model  │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Sleep Quality       │
                │ Prediction Result   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Recommendation      │
                │ Engine              │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ User Dashboard      │
                │ & Insights          │
                └─────────────────────┘
```

---

# 🔄 Working of the System

## 1. Data Collection

The system collects information related to a user's lifestyle and daily habits. These parameters can include:

* Sleep duration
* Stress level
* Physical activity
* Exercise habits
* Caffeine consumption
* Screen time
* Bedtime phone usage
* Digital wellbeing patterns
* Daily routine information

These inputs provide the system with information required to analyze the user's lifestyle patterns.

---

## 2. Data Preprocessing

Raw data cannot always be directly provided to a Machine Learning model. Therefore, preprocessing is performed before prediction.

The preprocessing stage may include:

* Handling missing values
* Removing or correcting invalid data
* Encoding categorical values
* Selecting relevant features
* Preparing numerical features
* Transforming user input into a format suitable for the trained model

This step ensures that the input data is consistent with the format used during model training.

---

## 3. Machine Learning Model

The project uses Machine Learning algorithms to identify patterns between lifestyle habits and sleep quality.

The project evaluates Machine Learning approaches such as:

* Random Forest
* Logistic Regression
* XGBoost

The trained model learns relationships between input features and sleep quality categories.

For example, the model can learn patterns involving:

```text
High Stress + High Screen Time + Low Sleep Duration
                    ↓
             Poor Sleep Quality
```

or:

```text
Regular Exercise + Healthy Sleep Duration + Low Stress
                    ↓
             Better Sleep Quality
```

The system then uses the trained model to predict sleep quality for new user data.

---

# 🌲 Why Random Forest?

Random Forest is one of the important Machine Learning models used in this project.

It was selected because:

* It works effectively with structured and tabular data.
* It can handle multiple input features.
* It can identify complex relationships between lifestyle factors.
* It is useful for classification problems.
* It provides feature importance information.
* It helps identify which factors have a stronger influence on predictions.

Feature importance can also help make the recommendation system more meaningful by prioritizing factors that have a greater impact on the prediction.

---

# 🧠 Sleep Quality Prediction

After preprocessing the user input, the trained Machine Learning model predicts the sleep quality category.

The prediction can be displayed as:

* 🟢 **Good Sleep Quality**
* 🟡 **Average Sleep Quality**
* 🔴 **Poor Sleep Quality**

The result helps users understand their current sleep pattern based on the information provided.

---

# 💡 Personalized Recommendation System

One of the important components of the project is the recommendation engine.

Instead of only showing a prediction, the system provides suggestions based on the user's lifestyle data.

For example:

### High Screen Time

> Reduce screen exposure before bedtime and avoid using mobile devices for a period before sleeping.

### High Stress Level

> Consider stress management techniques such as meditation, relaxation, or maintaining a consistent daily routine.

### High Caffeine Consumption

> Avoid consuming caffeine close to bedtime.

### Low Physical Activity

> Include regular physical activity or exercise in your daily routine.

### Insufficient Sleep Duration

> Try to maintain a consistent sleep schedule and ensure sufficient sleep duration.

The recommendation system helps transform the Machine Learning prediction into actionable insights for the user.

---

# 🛠️ Technology Stack

## Programming Language

* Python

## Backend

* Flask

Flask is used to:

* Handle HTTP requests
* Process user input
* Connect the frontend with the Machine Learning model
* Generate prediction results
* Manage application routes
* Integrate database operations

## Machine Learning and Data Processing

* Scikit-learn
* Pandas
* Random Forest
* XGBoost

These technologies are used for:

* Data preprocessing
* Model training
* Model evaluation
* Sleep quality prediction
* Feature analysis

## Frontend

* HTML
* CSS
* Jinja Templates

The frontend provides an interactive interface where users can enter their information and view prediction results.

Jinja templates allow dynamic data from the Flask backend to be displayed on web pages.

## Database

* SQLite

SQLite is used to store:

* User information
* Application data
* Sleep prediction history

## Model Storage

Trained Machine Learning models and preprocessing objects can be stored using:

* `.pkl`
* `.joblib`

This allows the application to load the trained model without retraining it every time the application starts.

---

# 📂 Project Workflow

```text
User Input
    ↓
Input Validation
    ↓
Data Preprocessing
    ↓
Feature Preparation
    ↓
Trained ML Model
    ↓
Sleep Quality Prediction
    ↓
Recommendation Generation
    ↓
Results Dashboard
    ↓
Store Prediction History
```

---

# 📊 Machine Learning Workflow

The Machine Learning pipeline follows these stages:

### Step 1: Data Collection

Lifestyle and digital wellbeing data is collected from available datasets and user inputs.

### Step 2: Data Cleaning

The dataset is cleaned by handling missing or inconsistent values.

### Step 3: Feature Engineering

Relevant features affecting sleep quality are selected.

### Step 4: Data Encoding

Categorical features are converted into numerical formats suitable for Machine Learning algorithms.

### Step 5: Model Training

Machine Learning models are trained using the prepared dataset.

### Step 6: Model Evaluation

The performance of models can be evaluated using metrics such as:

* Accuracy
* Precision
* Recall
* F1 Score

### Step 7: Model Selection

The best-performing model is selected for integration into the web application.

### Step 8: Deployment

The trained model is integrated with the Flask backend.

---

# 🌐 Web Application Flow

The web application works as follows:

```text
User Opens Website
        ↓
User Enters Lifestyle Information
        ↓
Flask Receives Data
        ↓
Input Validation
        ↓
Data Preprocessing
        ↓
ML Model Prediction
        ↓
Recommendation Engine
        ↓
Prediction Result Displayed
        ↓
Data Stored for Future Analysis
```

---

# 📋 Functional Requirements

The system should be able to:

* Collect user lifestyle information.
* Process and validate user inputs.
* Analyze digital wellbeing data.
* Predict sleep quality using Machine Learning.
* Classify sleep quality into different categories.
* Generate personalized recommendations.
* Display results through a web interface.
* Store user and prediction information.
* Provide an accessible and easy-to-use experience.

---

# 🎯 Project Objectives

The major objectives of this project are:

1. To develop an AI-based system for predicting sleep quality.
2. To analyze lifestyle factors affecting sleep.
3. To integrate digital wellbeing information into sleep analysis.
4. To use Machine Learning algorithms for classification.
5. To provide personalized recommendations.
6. To develop an affordable software-based alternative to hardware-dependent monitoring systems.
7. To create an easy-to-use web application for users.
8. To increase awareness about the relationship between daily habits and sleep quality.

---

# 🚀 Installation and Setup

## 1. Clone the Repository

```bash
git clone https://github.com/rajnandinibawne/AI-Sleep-Quality-Prediction.git
```

## 2. Navigate to the Project Directory

```bash
cd AI-Sleep-Quality-Prediction
```

## 3. Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 5. Run the Application

```bash
python app.py
```

The application will start on the local server.

---

# 🔮 Future Enhancements

The project can be extended in several ways:

* Integration with wearable devices and fitness trackers.
* Real-time sleep and activity monitoring.
* Mobile application development.
* Integration with smartphone digital wellbeing APIs.
* Cloud deployment using AWS or Google Cloud.
* Advanced deep learning models.
* Explainable AI (XAI) for better prediction transparency.
* IoT integration with smart lights or smart home devices.
* Long-term sleep pattern tracking.
* Personalized notifications and digital wellbeing alerts.
* Enhanced privacy and security mechanisms.

---

# 🧩 Real-World Applications

This project can be useful in areas such as:

* Personal health monitoring
* Digital wellbeing applications
* Employee wellness platforms
* Student wellbeing systems
* Smart healthcare applications
* AI-assisted health monitoring
* Lifestyle analysis platforms

---

# 📈 Conclusion

The **AI Sleep Quality Prediction** project demonstrates how Artificial Intelligence and Machine Learning can be used to analyze the relationship between daily lifestyle habits, digital wellbeing, and sleep quality.

The system provides an accessible software-based approach for predicting sleep quality without requiring expensive medical equipment or specialized hardware. By combining Machine Learning predictions with personalized recommendations, the application helps users better understand how their daily habits may influence their sleep.

The project demonstrates the integration of multiple technologies, including **Machine Learning, Python, Flask, web development, data preprocessing, and database management**, into a complete AI-powered application.

The ultimate goal of the system is to promote better awareness of healthy sleep habits and provide users with meaningful insights that can help improve their overall wellbeing.

---

# 👩‍💻 Authors

**Rajnandini Bawne**
**Ruchi Barne**
**Aditya Daphal**

---

# 🏆 Research Paper Publication

This project is also associated with our published research paper:

“An AI-Driven Framework for Predicting Sleep Quality and Delivering Personalized Recommendations Using Digital Wellbeing and Lifestyle Data”

You can read the paper here: [https://lnkd.in/dpSB5M3k](https://www.linkedin.com/safety/go/?url=https%3A%2F%2Flnkd.in%2FdpSB5M3k&urlhash=Dr4n&mt=_5QWJQqpDcQNCSqi9EekDnTX9T91FTF_IulejabK1QzcVm_bxbBD7Efj5pAx_-AhFWOn8NgKI7zFAvl_WGslY-bz-qi6KHGmsqz1NhkRoTu7kLEscyh8XiQgPx8&isSdui=true&lipi=urn%3Ali%3Apage%3Ad_flagship3_detail_base%3B7i2rksGlT9qWwi9s28pXMw%3D%3D)


The research focuses on using Artificial Intelligence and Machine Learning to analyze lifestyle and digital wellbeing factors such as screen time, stress, physical activity, caffeine consumption, and sleep duration. The system predicts sleep quality and provides personalized recommendations to promote better sleep habits.

Our research contributes to the fields of AI, Machine Learning, Digital Wellbeing, and Healthcare Technology. The project presentation also notes that the work was published in the Springer ETMIS Conference Proceedings.

