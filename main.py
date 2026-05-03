from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import numpy as np
from fastapi import Form
from fastapi.responses import FileResponse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, confusion_matrix
import joblib
import os

app = FastAPI(title="Autonomous ML Pipeline Builder API")

# Ensure models directory exists
MODELS_DIR = "models"
if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    try:
        contents = await file.read()
        # Read the CSV file using Pandas
        df = pd.read_csv(io.BytesIO(contents))
        
        # Get preview data (first 10 rows)
        preview_data = df.head(10).to_dict(orient="records")
        columns = df.columns.tolist()
        
        # Get basic statistics/info
        row_count = len(df)
        col_count = len(columns)
        
        # Missing values
        missing_values = df.isnull().sum().to_dict()
        
        # Feature types
        feature_types = df.dtypes.astype(str).to_dict()
        
        # Summary statistics
        import numpy as np
        summary_stats = df.describe().replace({np.nan: None}).to_dict()
        
        # Correlation heatmap
        numeric_df = df.select_dtypes(include='number')
        if not numeric_df.empty:
            correlation = numeric_df.corr().replace({np.nan: None}).to_dict()
        else:
            correlation = {}
        
        return {
            "filename": file.filename,
            "row_count": row_count,
            "column_count": col_count,
            "columns": columns,
            "preview": preview_data,
            "missing_values": missing_values,
            "feature_types": feature_types,
            "summary_stats": summary_stats,
            "correlation": correlation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.post("/preprocess")
async def preprocess_dataset(file: UploadFile = File(...), target_column: str = Form(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        if target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found in dataset.")
        
        # Identify columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target column from features list
        if target_column in numeric_cols:
            numeric_cols.remove(target_column)
        if target_column in cat_cols:
            cat_cols.remove(target_column)

        # 1. Handle missing values
        # Numeric columns: fill with mean
        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            
        # Categorical columns: fill with mode
        if cat_cols:
            for col in cat_cols:
                if not df[col].mode().empty:
                    df[col] = df[col].fillna(df[col].mode()[0])
                else:
                    df[col] = df[col].fillna("Missing")
        
        # Target column missing values (drop rows if target is missing)
        df = df.dropna(subset=[target_column])
        
        # 2. Encode categorical variables
        encoded_cols = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = df[col].astype(str)
            df[col] = le.fit_transform(df[col])
            encoded_cols[col] = [str(c) for c in le.classes_]
            
        # Also encode target if it's categorical
        target_is_categorical = df[target_column].dtype == 'object' or df[target_column].dtype == 'category'
        if target_is_categorical:
            le_target = LabelEncoder()
            df[target_column] = le_target.fit_transform(df[target_column].astype(str))
            target_classes = [str(c) for c in le_target.classes_]
        else:
            target_classes = None

        # 3. Train-test split
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 4. Scale numerical features
        scaler = StandardScaler()
        # Scale all features (now all are numeric)
        if not X_train.empty:
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Convert back to DataFrame for preview
            X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
            processed_preview = X_train_df.head(5).to_dict(orient="records")
        else:
            X_train_scaled = X_train.values
            X_test_scaled = X_test.values
            processed_preview = []
            
        return {
            "message": "Preprocessing completed successfully",
            "target_column": target_column,
            "is_classification": target_is_categorical,
            "target_classes": target_classes,
            "train_test_split": {
                "X_train_shape": list(X_train_scaled.shape),
                "X_test_shape": list(X_test_scaled.shape),
                "y_train_shape": list(y_train.shape),
                "y_test_shape": list(y_test.shape)
            },
            "processed_preview": processed_preview,
            "preprocessing_steps": [
                "Missing values handled (mean for numeric, mode for categorical)",
                f"Categorical variables encoded: {list(cat_cols)}",
                "Features scaled using StandardScaler",
                "Data split into 80% training and 20% testing sets"
            ]
        }
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error preprocessing dataset: {str(e)}")

@app.post("/train")
async def train_models(file: UploadFile = File(...), target_column: str = Form(None)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # 1. Detect target column if not provided
        if not target_column:
            target_column = df.columns[-1]
            detection_log = f"Target column automatically detected: '{target_column}' (last column)."
        else:
            if target_column not in df.columns:
                raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found.")
            detection_log = f"Using provided target column: '{target_column}'."

        # 2. Detect task type (Classification or Regression)
        unique_values = df[target_column].nunique()
        is_categorical = df[target_column].dtype == 'object' or df[target_column].dtype == 'category'
        
        if is_categorical:
            is_classification = True
        elif unique_values < 10: 
            is_classification = True
        else:
            is_classification = False
            
        # 3. Preprocess for training
        df = df.dropna(subset=[target_column])
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        if target_column in numeric_cols: numeric_cols.remove(target_column)
        if target_column in cat_cols: cat_cols.remove(target_column)
        
        if numeric_cols:
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Missing")
            
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
            
        target_encoder = None
        if is_classification:
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(df[target_column].astype(str))
            target_classes = [str(c) for c in target_encoder.classes_]
        else:
            y = df[target_column].values
            target_classes = None
            
        X = df.drop(columns=[target_column])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        results = []
        visualization_data = {}
        
        if is_classification:
            models = {
                "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
                "SVM": SVC(probability=True, random_state=42)
            }
            
            for name, model in models.items():
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='weighted')
                cm = confusion_matrix(y_test, y_pred).tolist()
                
                results.append({
                    "model": name,
                    "metrics": {
                        "Accuracy": round(float(acc), 4),
                        "F1-Score": round(float(f1), 4)
                    },
                    "main_score": acc,
                    "confusion_matrix": cm
                })
            
            best_model_data = max(results, key=lambda x: x["main_score"])
            
            # Feature Importance for Best Model
            feature_names = X.columns.tolist()
            importance = []
            
            best_clf = models[best_model_data["model"]]
            if hasattr(best_clf, 'feature_importances_'):
                importance = best_clf.feature_importances_.tolist()
            elif hasattr(best_clf, 'coef_'):
                # For linear models, use coefficients
                if len(best_clf.coef_.shape) > 1:
                    # Multi-class linear model: use mean absolute coefficient
                    importance = np.abs(best_clf.coef_).mean(axis=0).tolist()
                else:
                    importance = best_clf.coef_.tolist()
            
            importance_data = []
            if importance:
                importance_data = sorted(
                    [{"feature": name, "importance": round(float(imp), 4), "abs_importance": abs(float(imp))} for name, imp in zip(feature_names, importance)],
                    key=lambda x: x["abs_importance"],
                    reverse=True
                )

            # Generate simple explanation
            top_features = [item["feature"] for item in importance_data[:3]]
            explanation = f"The {best_model_data['model']} model primarily relied on {', '.join(top_features)} to make predictions. "
            
            feature_impacts = []
            for item in importance_data[:5]:
                impact = "positive" if item["importance"] > 0 else "negative"
                feature_impacts.append(f"{item['feature']} ({impact})")

            if best_model_data['main_score'] > 0.9:
                explanation += f"The model shows exceptional performance, effectively utilizing {importance_data[0]['feature']} as the most significant predictor. "
            else:
                explanation += "The model captures key patterns, though some noise remains in the less significant features. "
            
            explanation += f"Key drivers identified: {', '.join(feature_impacts[:3])}."

            visualization_data = {
                "confusion_matrix": best_model_data["confusion_matrix"],
                "labels": target_classes,
                "feature_importance": importance_data,
                "explanation": explanation,
                "top_features": importance_data[:5]
            }

            # Save Best Model and Metadata (Classification)
            best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
            metadata_path = os.path.join(MODELS_DIR, "best_model_metadata.joblib")
            
            joblib.dump(models[best_model_data["model"]], best_model_path)
            
            metadata = {
                "target_column": target_column,
                "task_type": "Classification",
                "features": X.columns.tolist(),
                "cat_cols": cat_cols,
                "numeric_cols": numeric_cols,
                "scaler": scaler,
                "encoders": encoders,
                "target_encoder": target_encoder,
                "is_classification": True,
                "target_classes": target_classes
            }
            joblib.dump(metadata, metadata_path)
        else:
            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
                "SVR": SVR()
            }
            
            for name, model in models.items():
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                plot_points = [{"actual": float(a), "predicted": float(p)} for a, p in zip(y_test, y_pred)]
                
                results.append({
                    "model": name,
                    "metrics": {
                        "RMSE": round(float(rmse), 4),
                        "R2-Score": round(float(r2), 4)
                    },
                    "main_score": r2,
                    "plot_data": plot_points
                })
            
            best_model_data = max(results, key=lambda x: x["main_score"])
            
            # Feature Importance for Best Model (Regressor)
            feature_names = X.columns.tolist()
            importance = []
            
            best_reg = models[best_model_data["model"]]
            if hasattr(best_reg, 'feature_importances_'):
                importance = best_reg.feature_importances_.tolist()
            elif hasattr(best_reg, 'coef_'):
                importance = best_reg.coef_.tolist()
                
            importance_data = []
            if importance:
                importance_data = sorted(
                    [{"feature": name, "importance": round(float(imp), 4), "abs_importance": abs(float(imp))} for name, imp in zip(feature_names, importance)],
                    key=lambda x: x["abs_importance"],
                    reverse=True
                )

            # Generate simple explanation
            top_features = [item["feature"] for item in importance_data[:3]]
            explanation = f"The {best_model_data['model']} identified {', '.join(top_features)} as the key drivers for predicting {target_column}. "
            
            feature_impacts = []
            for item in importance_data[:5]:
                impact = "increases" if item["importance"] > 0 else "decreases"
                feature_impacts.append(f"{item['feature']} ({impact} prediction)")

            if best_model_data['main_score'] > 0.8:
                explanation += f"The strong R2-Score indicates that variations in {importance_data[0]['feature']} directly correspond to changes in {target_column}. "
            else:
                explanation += "The model reveals interesting correlations, though the complexity of the target suggests other hidden factors might be at play. "
            
            explanation += f"Top predictors: {', '.join(feature_impacts[:3])}."

            # Save Best Model and Metadata
            best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
            metadata_path = os.path.join(MODELS_DIR, "best_model_metadata.joblib")
            
            joblib.dump(best_reg, best_model_path)
            
            metadata = {
                "target_column": target_column,
                "task_type": "Regression",
                "features": X.columns.tolist(),
                "cat_cols": cat_cols,
                "numeric_cols": numeric_cols,
                "scaler": scaler,
                "encoders": encoders,
                "target_encoder": None,
                "is_classification": False
            }
            joblib.dump(metadata, metadata_path)

            visualization_data = {
                "plot_data": best_model_data["plot_data"],
                "feature_importance": importance_data,
                "explanation": explanation,
                "top_features": importance_data[:5]
            }

        return {
            "status": "success",
            "target_column": target_column,
            "task_type": "Classification" if is_classification else "Regression",
            "detection_log": detection_log,
            "results": results,
            "best_model": {
                "name": best_model_data["model"],
                "metrics": best_model_data["metrics"],
                "explanation": explanation,
                "feature_importance": importance_data
            },
            "visualization": visualization_data,
            "dataset_info": {
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "feature_count": X.shape[1]
            }
        }
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error in ML pipeline: {str(e)}")

@app.get("/download-model")
async def download_model():
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model file not found. Please train a model first.")
    return FileResponse(path=model_path, filename="best_model.joblib", media_type='application/octet-stream')

@app.post("/predict")
async def predict(data: dict):
    """
    Expects a dictionary of feature values.
    Example: {"feature1": 10, "feature2": "category_a"}
    """
    model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    metadata_path = os.path.join(MODELS_DIR, "best_model_metadata.joblib")
    
    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        raise HTTPException(status_code=404, detail="Model or metadata not found. Please train a model first.")
    
    try:
        model = joblib.load(model_path)
        meta = joblib.load(metadata_path)
        
        # Create a DataFrame from input data
        input_df = pd.DataFrame([data])
        
        # Ensure all required features are present
        missing_features = [f for f in meta["features"] if f not in input_df.columns]
        if missing_features:
            raise HTTPException(status_code=400, detail=f"Missing features: {missing_features}")
            
        # Reorder columns to match training data
        input_df = input_df[meta["features"]]
        
        # Process categorical features
        for col in meta["cat_cols"]:
            le = meta["encoders"][col]
            # Handle unseen labels by mapping them to the most frequent label or a default
            # For simplicity, we'll try-except it
            try:
                input_df[col] = le.transform(input_df[col].astype(str))
            except ValueError:
                # If unseen, use the first class as fallback
                input_df[col] = le.transform([le.classes_[0]])[0]
                
        # Scale features
        X_scaled = meta["scaler"].transform(input_df)
        
        # Predict
        prediction = model.predict(X_scaled)
        
        # Inverse transform target if classification
        if meta["is_classification"] and meta["target_encoder"]:
            final_prediction = meta["target_encoder"].inverse_transform(prediction.astype(int))[0]
        else:
            final_prediction = float(prediction[0])
            
        return {
            "prediction": final_prediction,
            "task_type": meta["task_type"],
            "target_column": meta["target_column"]
        }
    except Exception as e:
        import traceback
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
