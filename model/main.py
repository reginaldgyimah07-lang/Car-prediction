import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report 
from sklearn.model_selection import train_test_split
import numpy as np
import pickle as pk


def create_model(rd_data):
  
    rd_data = rd_data[rd_data['Price'] < 200000]

    x = rd_data.drop(['Price', 'Model'], axis = 1 )
    y = np.log1p(rd_data['Price'])

    x = pd.get_dummies(x)
    pk.dump(x.columns.tolist(), open("model_columns.pkl", "wb"))
   
    #data spliting
    x_train ,x_test ,y_train ,y_test = train_test_split(
    x, y, test_size = 0.2, random_state=42
    )
    
    #scaling the data
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    

    #model training
    model = LinearRegression()
    model.fit(x_train, y_train)

    #saving the trained model
    with open("model.pkl", "wb") as f:
         pk.dump(model, f)

    #evaluating the model
    y_predict = model.predict(x_test)

    y_test_actual = np.expm1(y_test)
    y_pred_actual = np.expm1(y_predict)

    #testing for accuracy and classification
    print(" MAE: ", accuracy_score(y_test_actual, y_pred_actual))

    print("R2 Score", classification_report(y_test_actual, y_pred_actual))
    
    return model, scaler


 

def clean_data():
  rd_data = pd.read_csv("data_set/car_price_prediction.csv")
  rd_data = rd_data.drop(['ID'], axis=1, errors='coerce')
    
  rd_data = rd_data.replace('-', None)

  #rd_data['Price', 'Levy', 'Model', 'Mileage'] = pd.to_numeric(rd_data['Price', 'Levy'])
  rd_data['Price'] = pd.to_numeric(rd_data['Price'], errors='coerce')
  rd_data['Levy'] = pd.to_numeric(rd_data['Levy'], errors='coerce')

  rd_data['Mileage'] = rd_data['Mileage'].astype(str).str.replace(' km', '')
  rd_data['Mileage'] = pd.to_numeric(rd_data['Mileage'], errors='coerce')

  rd_data['Leather interior'] = rd_data['Leather interior'].map({'Yes': 1,'No': 0 })

  rd_data = rd_data.dropna(subset=['Price'])

  return rd_data


def main():
 clean=clean_data()
 print(clean.head())
 create_model(clean)



if __name__ == '__main__':
 main()