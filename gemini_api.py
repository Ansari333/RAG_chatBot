import os
import requests

def call_gemini_api(prompt):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY not found. Please set your API key.")
        return "API key not found."

    base_url = "https://generativelanguage.googleapis.com/v1beta"
    models = ["gemini-2.5-flash", "gemini-2.5-pro"]

    for model in models:
        url = f"{base_url}/models/{model}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        try:
            response = requests.post(url, headers={"Content-Type": "application/json"},
                                     json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()

            candidates = data.get("candidates", [])
            if not candidates:
                continue
            parts = candidates[0].get("content", {}).get("parts", [])
            if not parts:
                continue
            return parts[0].get("text", "No text in response.")
        except requests.HTTPError as e:
            print(f"⚠️ Model {model} failed ({e}). Trying next...")
            continue
        except Exception as e:
            print(f"⚠️ Gemini API error: {e}")
            continue

    return "❌ All Gemini models failed."
