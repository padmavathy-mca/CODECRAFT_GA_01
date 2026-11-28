import os
import requests

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

os.makedirs("data", exist_ok=True)
text = requests.get(URL, timeout=30).text

with open("data/train.txt", "w", encoding="utf-8") as f:
    f.write(text)

print(f"Saved {len(text)/1024:.0f} KB")
print(text[:300])