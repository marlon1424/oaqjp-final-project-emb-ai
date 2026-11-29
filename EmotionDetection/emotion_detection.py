import requests
import json

def emotion_detector(text_to_analyze):
    url = 'https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict'
    header = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    my_obj = { "raw_document": { "text": text_to_analyze } }
    response = requests.post(url, json = my_obj, headers = header)

    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }
        
    res_dict = json.loads(response.text)
    emotions = res_dict["emotionPredictions"][0]["emotion"]
    anger = emotions["anger"]
    disgust = emotions["disgust"]
    fear = emotions["fear"]
    joy = emotions["joy"]
    sadness = emotions["sadness"]
    scores = [anger, disgust, fear, joy, sadness]  
    dom_score = 0
    dom_key = None

    for i in scores:
        curr_score = i
        if curr_score > dom_score:
            dom_score = curr_score
    
    for key, value in emotions.items():
        if value == dom_score:
            dom_key = key

    emotions["dominant_emotion"] = dom_key
    return emotions
