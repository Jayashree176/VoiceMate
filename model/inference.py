import joblib

def model_fn(model_dir):
    model = joblib.load(f"{model_dir}/model_fast.pkl")
    vectorizer = joblib.load(f"{model_dir}/vectorizer.pkl")
    return model, vectorizer

def input_fn(request_body, request_content_type):
    return request_body

def predict_fn(input_data, model_tuple):
    model, vectorizer = model_tuple
    X = vectorizer.transform([input_data])
    pred = model.predict(X)[0]
    return pred

def output_fn(prediction, content_type):
    return prediction