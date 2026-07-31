# def predict_risk(values):
#     ...

import math

feature_order = [
    "BMI",
    "age",
    "married",
    "male_gender",
    "hgb_centered",
    "log_creat_centered",
    "adv_HIV",
    "arv_naive",
    "urban_clinic",
]

feature_labels = {
    "BMI": "BMI (kg/m²)",
    "age": "Age (years)",
    "married": "Married",
    "male_gender": "Gender: Male",
    "hgb_centered": "Hemoglobin",
    "log_creat_centered": "Log Creatinine",
    "adv_HIV": "Advanced HIV",
    "arv_naive": "ARV Naive",
    "urban_clinic": "Urban Clinic",
}

scaler_mean = [
    26.87439516129032,
    46.90524193548387,
    0.5826612903225806,
    0.5020161290322581,
    0.04262096774193549,
    0.025282258064516127,
    0.1592741935483871,
    0.41330645161290325,
    0.4939516129032258,
]

scaler_scale = [
    5.130208765038691,
    15.318036120424463,
    0.49311977356642883,
    0.49999593520720276,
    1.553351328022747,
    0.4081435460733794,
    0.3659315848869813,
    0.4924268764680235,
    0.4999634156751147,
]

coefficients = [
    0.8897392029384276,
    1.3712557426982364,
    -0.19974636029891965,
    0.5720463654322945,
    -0.40327903561737477,
    0.2271543858637419,
    0.45284404685150126,
    -0.22716923676061648,
    -0.29865458149163493,
]

intercept = -0.164320260782196


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def predict_risk(values):
    """
    values is a dictionary like:

    {
        "BMI":26,
        "age":45,
        ...
    }
    """

    logit = intercept
    contributions = []

    for i, feature in enumerate(feature_order):

        value = float(values[feature])

        z = (value - scaler_mean[i]) / scaler_scale[i]

        contribution = coefficients[i] * z

        logit += contribution

        contributions.append({
            "key": feature,
            "label": feature_labels[feature],
            "contribution": contribution
        })

    probability = sigmoid(logit)

    contributions.sort(
        key=lambda c: abs(c["contribution"]),
        reverse=True
    )

    return probability, contributions[:4]