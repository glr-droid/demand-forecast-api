### Building the container for the demand forecast API

# Same Python version used to train and save the model in Assignment #1
FROM python:3.13-slim

WORKDIR /code

# Installing the libraries before copying the code, so this step is reused when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copying the API code and the saved model
COPY app/ app/
COPY models/ models/

# Starting the API on the port given by the cloud platform (8000 when running locally)
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}