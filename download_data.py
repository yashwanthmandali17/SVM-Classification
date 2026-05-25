import requests
import os

os.makedirs(
    "data",
    exist_ok=True
)

datasets={

"Iris":
"https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",

"Diabetes":
"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",

"Wine":
"https://raw.githubusercontent.com/plotly/datasets/master/winequality-red.csv"

}

for name,url in datasets.items():

    response=requests.get(url)

    filename=name+".csv"

    with open(

        "data/"+filename,

        "wb"

    ) as f:

        f.write(
            response.content
        )

print("Datasets Ready")