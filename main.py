from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

app = Flask(__name__)

# Анализ настроения
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

# Генерация текста
generator = pipeline("text-generation", model="sberbank-ai/rugpt3medium_based_on_gpt2")
tokenizer = AutoTokenizer.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")
model = AutoModelForCausalLM.from_pretrained("sberbank-ai/rugpt3medium_based_on_gpt2")

def generate_recommendation(mood):
    prompt = (f"Посоветуй только один популярный фильм для человека, у которого {mood} настроение. "
              f"Напиши только название фильма, без описаний и комментариев.")
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_length=70,
        do_sample=True,
        top_p=0.7,
        temperature=0.5,
        num_return_sequences=1
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    raw = text[len(prompt):].strip()
    return extract_film_title(raw)

def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return "Начало (2010)"
    m = re.search(r'«([^»]+)»', generated_text)
    if m:
        return m.group(1).strip()
    lines = generated_text.splitlines()
    if lines:
        return lines[0][:80].strip()
    return "Матрица"

@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""
    generate = ""
    persent_otver = 0
    ai_first_text = ""
    label = ""

    if request.method == "POST":
        user_text = request.form["message"]
        result = sentiment_analyzer(user_text)[0]
        label = result["label"]
        persent_otver = round(result["score"] * 100, 2)

        # Генерация обычного текста
        generate = generator(user_text)[0]['generated_text']

        # Определяем настроение
        if label == "POSITIVE":
            mood = "хорошее"
        elif label == "NEGATIVE":
            mood = "плохое"
        else:
            mood = "нейтральное"

        # Генерируем фильм
        ai_first_text = generate_recommendation(mood)
        recommendation = f"Фильм на вечер: {ai_first_text}"

    return render_template(
        "index.html",
        recommendation=recommendation,
        user_text=user_text,
        ai_first_text=ai_first_text,
        persent_otver=persent_otver,
        generate=generate,
        label=label
    )

if __name__ == "__main__":
    app.run(debug=True)