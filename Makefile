.PHONY: build run docker-build docker-run test clean

build:
	go build -o bin/docextract-api ./cmd/server

run: build
	./bin/docextract-api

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
	rm -rf bin/
	docker compose down -v
