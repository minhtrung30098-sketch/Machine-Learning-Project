import os
import urllib.request

DATA_URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "raw")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "data.csv")


def download_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(OUTPUT_PATH):
        print(f"File da ton tai tai: {OUTPUT_PATH}")
        return

    print("Dang tai dataset UCI ID 697 (Predict Students' Dropout and Academic Success)...")
    urllib.request.urlretrieve(DATA_URL, OUTPUT_PATH)
    size_kb = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"Tai thanh cong! Da luu tai: {OUTPUT_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    download_dataset()
