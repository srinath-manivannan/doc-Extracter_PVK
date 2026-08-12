.PHONY: build run docker-build docker-run docker-stop test-extract test-health clean

build:
	python3 -m compileall app scripts

run: build
	python3 -m app.main

docker-build:
	docker build -t docextract-api .

docker-run:
	docker rm -f docextract-api >/dev/null 2>&1 || true
	docker run -d --name docextract-api -p 8080:8080 \
		--tmpfs /tmp/docextract-uploads:rw,size=512m,mode=1777 \
		-v docextract-bills:/app/data \
		docextract-api

docker-stop:
	docker rm -f docextract-api

test-extract:
	@echo "Testing with an image file..."
	curl -s -X POST http://localhost:8080/api/v1/extract \
		-F "file=@$(FILE)" | jq .

test-health:
	curl -s http://localhost:8080/health | jq .

clean:
	rm -rf app/__pycache__ scripts/__pycache__
	docker rm -f docextract-api >/dev/null 2>&1 || true
