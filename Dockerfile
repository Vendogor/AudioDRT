FROM python:3.10-slim

WORKDIR /app

# Копируем только зависимостии устанавливаем
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем остальной код и скрипты
COPY . .

# 
ENTRYPOINT ["bash", ""]
