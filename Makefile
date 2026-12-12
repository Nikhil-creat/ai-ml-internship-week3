.PHONY: install test demo api drift-demo simulator docker-build docker-run

install:
	pip install -r requirements.txt

test:
	python -m pytest -q

demo:
	python predict.py --demo

api:
	python api.py

drift-demo:
	python monitor.py --new customer_churn_cleaned.csv

simulator:
	python build_simulator.py

docker-build:
	docker build -t churn-api .

docker-run:
	docker run --rm -p 8000:8000 churn-api
