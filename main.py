import os
from dotenv import load_dotenv
from openai import OpenAI
#comment
load_dotenv()

client = OpenAI()

print(os.getenv("OPENAI_API_KEY"))
prompt = input("Wpisz pytanie: ").strip()

client.api_key = os.getenv("OPENAI_API_KEY")

response = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt,
    )
print(response.output_text)