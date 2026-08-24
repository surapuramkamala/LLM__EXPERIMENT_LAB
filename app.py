import os
import time

import ollama
from dotenv import load_dotenv
from google import genai


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

GOOGLE_MODEL = "gemini-3.6-flash"
OLLAMA_MODEL = "llama3.2"


# ============================================================
# CLIENTS
# ============================================================

google_client = genai.Client(
    api_key=GOOGLE_API_KEY
)


# ============================================================
# GOOGLE GEMINI
# ============================================================

def call_google(question):

    start = time.perf_counter()

    try:

        chat = google_client.chats.create(
            model=GOOGLE_MODEL
        )

        response = chat.send_message(
            question
        )

        end = time.perf_counter()

        usage = response.usage_metadata

        input_tokens = usage.prompt_token_count or 0
        output_tokens = usage.candidates_token_count or 0
        total_tokens = usage.total_token_count or 0

        return {
            "model": GOOGLE_MODEL,
            "output": response.text,
            "time": round(end - start, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost": 0.0,
            "success": True
        }

    except Exception as e:

        return {
            "model": GOOGLE_MODEL,
            "output": "",
            "time": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "success": False,
            "error": str(e)
        }

# ============================================================
# OLLAMA
# ============================================================

def call_ollama(question):

    start = time.perf_counter()

    try:

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": question
                }
            ]
        )

        end = time.perf_counter()

        input_tokens = response.get(
            "prompt_eval_count",
            0
        )

        output_tokens = response.get(
            "eval_count",
            0
        )

        return {
            "model": OLLAMA_MODEL,
            "output": response["message"]["content"],
            "time": round(end - start, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": (
                input_tokens + output_tokens
            ),
            "cost": 0.0,
            "success": True
        }

    except Exception as e:

        return {
            "model": OLLAMA_MODEL,
            "output": "",
            "time": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "success": False,
            "error": str(e)
        }


# ============================================================
# MAIN
# ============================================================

def main():

    question = input(
        "Enter your question: "
    )

    print("\nRunning Google Gemini...")
    google_result = call_google(question)

    print("Running Ollama...")
    ollama_result = call_ollama(question)

    results = [
        google_result,
        ollama_result
    ]

    print("\n" + "=" * 60)
    print("LLM COMPARISON")
    print("=" * 60)

    for result in results:

        print("\nModel:", result["model"])
        print("Output:", result["output"])

        print(
            "Response Time:",
            result["time"],
            "seconds"
        )

        print(
            "Input Tokens:",
            result["input_tokens"]
        )

        print(
            "Output Tokens:",
            result["output_tokens"]
        )

        print(
            "Total Tokens:",
            result["total_tokens"]
        )

        print(
            "Estimated Cost:",
            result["cost"]
        )

        print(
            "Success:",
            result["success"]
        )

        if not result["success"]:

            print(
                "Error:",
                result["error"]
            )

        print("-" * 60)


if __name__ == "__main__":
    main()

