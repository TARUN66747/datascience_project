# -*- coding: utf-8 -*-
"""
Created on Sun Jul 12 09:15:20 2026

@author: Lenovo
"""
import os
import joblib
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


MODEL_FILE = "model.pkl"
PIPELINE_FILE = 'pipeline.pkl'

def build_pipeline(num_attributes,cat_attributes):
    
        #lets make the pipeline
         num_pipeline = Pipeline([
             ("imputer",SimpleImputer(strategy = "median")),
             ("scalar",StandardScaler())
             ])
         Cat_pipeline = Pipeline([
             ("onehot",OneHotEncoder(handle_unknown = "ignore"))
             ])
    
        #construct the full pipeline
         full_pipeline = ColumnTransformer([
             ("num",num_pipeline,num_attributes),
             ("cat",Cat_pipeline,cat_attributes)
             ])
         
         return full_pipeline
     
if not os.path.exists(MODEL_FILE):
    #LETS TRAIN THE MODEL
    #load the dataset
        housing = pd.read_csv("housing.csv")
    
    
                # 2. Create a stratified test set
        housing["income_cat"] = pd.cut(housing["median_income"], bins=[0, 1.5, 3.0, 4.5, 6, np.inf], labels=[1, 2, 3, 4, 5]) 
        split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        
        for train_index, test_index in split.split(housing, housing['income_cat']):
            # Create distinct datasets using the original housing dataframe
            strat_train_set = housing.loc[train_index].drop('income_cat', axis=1)
            strat_test_set = housing.loc[test_index].drop('income_cat', axis=1).to_csv("input.csv",index= False)
            
            # Separate features and labels from the training set
            housing_labels = strat_train_set["median_house_value"].copy()
            housing_features = strat_train_set.drop("median_house_value", axis=1)
            
            # Correctly identify numerical features by dropping BOTH target and categorical columns
            num_attributes = housing_features.select_dtypes(include=[np.number]).columns.tolist()
            cat_attributes = ["ocean_proximity"]
            
            # Build and run the pipeline
            pipeline = build_pipeline(num_attributes, cat_attributes)
            housing_prepared = pipeline.fit_transform(housing_features)
            print(housing_prepared)
            
            model = RandomForestRegressor(random_state =42)
            model.fit(housing_prepared,housing_labels)
            joblib.dump(model,MODEL_FILE)
            joblib.dump(pipeline,PIPELINE_FILE)
            print("model is trained . congrats!!!")
            
else:
    # lets do inference
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    
    input_data = pd.read_csv('input.csv')
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['meadian_house_value'] = predictions
    
    input_data.to_csv("output.csv",index=False)
    print("Inference is complete,results saved to output.csv Enjoy!")
    
    
