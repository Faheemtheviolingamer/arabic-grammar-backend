from flask import Flask, request, jsonify
from dotenv import load_dotenv
from google import genai
import os
import json
import time

load_dotenv()

app = Flask(__name__)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise Exception("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

def build_prompt(level: int) -> str:
    return f"""
أنتَ معلم لغة عربية ممتاز لطلاب الصف الثامن.
أنشئ سؤال اختيار من متعدد عن نائب الفاعل.

الشروط:
- أنشئ جملة عربية واحدة صحيحة ومبنية للمجهول.
- اجعل السؤال دائمًا: ما هو نائب الفاعل؟
- أعطِ 4 خيارات فقط في القائمة options.
- خيار واحد فقط صحيح.
- أعد correct_index من 0 إلى 3.
- اكتب 4 شروح بالعربية فقط في القائمة explanations، شرح لكل خيار بالترتيب نفسه.
- إذا كان الخيار خطأ، اشرح لماذا هو خطأ.
- إذا كان الخيار صحيحًا، اشرح لماذا هو صحيح.
- لا تكتب أي شيء خارج JSON.
- كل خيار به كلمة واحدة فقط.
-كل level يكون الخيار مختلف

أعد JSON فقط بهذا الشكل:
{{
  "sentence": "كُسِرَ البابُ في العاصفة.",
  "question": "ما هو نائب الفاعل؟",
  "options": ["البابُ", "كُسِرَ", "في", "العاصفة"],
  "correct_index": 0,
  "explanations": [
    "صحيح، لأن «البابُ» هو نائب الفاعل في الجملة.",
    "خطأ، لأن «كُسِرَ» فعل مبني للمجهول وليس نائب فاعل.",
    "خطأ، لأن «في» حرف جر وليس نائب فاعل.",
    "خطأ، لأن «العاصفة» اسم مجرور بعد حرف الجر «في»."
  ]
}}

مستوى الصعوبة الحالي: {level}
"""

def extract_json(text: str) -> dict:
    text = text.strip()

    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)

    start = text.find("{")
    end = text.rfind("}") + 1

    if start == -1 or end <= 0:
        raise ValueError("No JSON found in model response")

    return json.loads(text[start:end])

def validate_data(data: dict) -> dict:
    required = ["sentence", "question", "options", "correct_index", "explanations"]
    for key in required:
        if key not in data:
            raise ValueError(f"Missing key: {key}")

    if not isinstance(data["options"], list) or len(data["options"]) != 4:
        raise ValueError("options must contain exactly 4 items")

    if not isinstance(data["explanations"], list) or len(data["explanations"]) != 4:
        raise ValueError("explanations must contain exactly 4 items")

    if not isinstance(data["correct_index"], int) or not (0 <= data["correct_index"] <= 3):
        raise ValueError("correct_index must be between 0 and 3")

    data["sentence"] = str(data["sentence"]).strip()
    data["question"] = "ما هو نائب الفاعل؟"
    data["options"] = [str(x).strip() for x in data["options"]]
    data["explanations"] = [str(x).strip() for x in data["explanations"]]

    return data

@app.route("/question", methods=["POST"])
def question():
    body = request.get_json(silent=True) or {}
    level = int(body.get("level", 1))

    last_error = None

    for delay in [1, 2, 4]:
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=build_prompt(level),
            )

            text = response.text or ""
            data = extract_json(text)
            data = validate_data(data)

            return jsonify(data)

        except Exception as e:
            last_error = e
            print("BACKEND ERROR:", repr(e))
            time.sleep(delay)

    return jsonify({"error": repr(last_error)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)