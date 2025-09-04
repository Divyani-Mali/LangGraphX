import requests

def fetch_daily_quote_core() -> str:
    """Core function that fetches a daily motivational quote"""
    try:
        res = requests.get("https://zenquotes.io/api/random")
        if res.status_code == 200:
            data = res.json()[0]
            return f"{data['q']} — {data['a']}"
    except Exception:
        pass
    return "Stay positive, keep pushing!"
