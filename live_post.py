"""Send a POST request to the deployed (live) API and print the result.

Usage (from the project root):
    uv run python live_post.py
    uv run python live_post.py https://another-url.onrender.com   # override URL
"""

import sys
from typing import Any

import requests

LIVE_URL = "https://census-income-project-api.onrender.com"

SAMPLE: dict[str, Any] = {
    "age": 42,
    "workclass": "Private",
    "fnlgt": 159449,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 5178,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


def main() -> None:
    base_url = sys.argv[1] if len(sys.argv) > 1 else LIVE_URL
    url = f"{base_url.rstrip('/')}/predict"

    print(f"POST {url}")
    response = requests.post(url, json=SAMPLE, timeout=120)

    print(f"Status code: {response.status_code}")
    if response.ok:
        print(f"Inference result: {response.json()['prediction']}")
    else:
        print(f"Error response: {response.text}")


if __name__ == "__main__":
    main()
