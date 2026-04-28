FROM public.ecr.aws/lambda/python:3.9

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY model.json .
COPY scaler.pkl .
COPY lambda_function.py .

CMD ["lambda_function.lambda_handler"]