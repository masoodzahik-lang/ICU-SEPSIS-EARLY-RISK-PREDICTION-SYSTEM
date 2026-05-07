# ICU SEPSIS EARLY RISK PREDICTION SYSTEM

## Early Sepsis Risk Prediction in ICU Patients using Machine Learning

---

# ABSTRACT

The Sepsis Early Warning System is a healthcare machine learning project developed to predict the early risk of sepsis in ICU patients using patient vital signs and laboratory values. Sepsis is a life-threatening medical condition caused by the body's extreme response to infection. Early detection of sepsis is very important because delayed treatment may lead to organ failure or death.

This project uses Machine Learning techniques to analyze patient data and predict whether a patient has a low, medium, or high risk of developing sepsis. A Random Forest Classifier model is used for prediction because of its good accuracy and reliability in medical datasets.

The system includes:

- Machine Learning model development
- Frontend user interface using Streamlit
- Backend prediction system
- Visualization graphs for prediction results
- Feature importance analysis

The application allows healthcare users to enter patient vital signs and instantly receive a sepsis risk prediction.

---

# INTRODUCTION

Healthcare systems generate a huge amount of patient data every day, especially inside Intensive Care Units (ICUs). Doctors and healthcare professionals continuously monitor patient vital signs such as heart rate, blood pressure, oxygen saturation, respiratory rate, and laboratory reports to identify critical medical conditions.

One of the most dangerous and life-threatening medical conditions in hospitals is sepsis. Sepsis occurs when the body's response to infection becomes uncontrolled and starts damaging organs and tissues.

This project uses Artificial Intelligence and Machine Learning technologies to detect sepsis risk early using ICU patient data.

---

# TECHNOLOGIES USED

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Streamlit | Frontend web application |
| Matplotlib | Data visualization |
| Seaborn | Graph plotting |

---

# INSTALLATION

## Install Required Libraries

```bash
pip install pandas numpy scikit-learn streamlit matplotlib seaborn joblib
```

## Run Application

```bash
streamlit run app.py
```

---

# PROJECT STRUCTURE

```text
Sepsis_Early_Warning_System/
│
├── app.py
├── project.ipynb
├── sepsis_model.pkl
├── Dataset.csv
├── requirements.txt
└── README.md
```

---

# CONCLUSION

The Sepsis Early Warning System is an intelligent healthcare prediction project developed using Machine Learning and Streamlit.

The system successfully analyzes ICU patient vital signs and laboratory parameters to predict the probability of sepsis risk at an early stage.

This project demonstrates how Artificial Intelligence and Machine Learning can improve healthcare systems through early disease detection and better patient monitoring.
