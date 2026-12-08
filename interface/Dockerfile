FROM python:3.14-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY interface/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY interface/ ./interface/

EXPOSE 8501

CMD ["streamlit", "run", "interface/app.py", "--server.address=0.0.0.0", "--server.port=8501"]