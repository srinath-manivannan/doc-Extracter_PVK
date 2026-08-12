.PHONY: build run docker-build docker-run docker-stop test-extract test-health clean

build:
	python3 -m compileall app scripts

run: build
	python3 -m app.main

docker-build:
	docker compose build

docker-run:
	docker compose up -d

docker-stop:
	docker compose down

test-extract:
	@echo "Testing with an image file..."
	curl -s -X POST http://localhost:8080/api/v1/extract \
		-F "file=@$(FILE)" | jq .

test-health:
	curl -s http://localhost:8080/health | jq .

clean:
	rm -rf app/__pycache__ scripts/__pycache__
	docker compose down -v
