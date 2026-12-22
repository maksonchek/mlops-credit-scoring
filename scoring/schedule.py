"""Ежесуточная проверка заявок, поступивших через API."""
from time import sleep

import requests

while True:
    try:
        response = requests.post("http://api:8000/monitor", timeout=180)
        print(response.status_code, response.text)
    except requests.RequestException as error:
        print("Сервис временно недоступен", error)
    sleep(24 * 60 * 60)
