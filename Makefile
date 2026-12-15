# Makefile Otomatisasi Evaluasi, Build, Push GHCR, Deploy Kubernetes, & Verifikasi SentimentFlow
# Penggunaan:
#   export GHCR_USER=<github_username>
#   make build && make push && make deploy && make verify

GHCR_USER ?= your-github-username
TAG ?= latest
REGISTRY := ghcr.io/$(GHCR_USER)/sentimentflow
NAMESPACE := sentimentflow

.PHONY: help preprocess evaluate benchmark build image-sizes push deploy deploy-monitoring verify self-heal port-forward inspect-cgroups clean

help:
	@echo "Perintah tersedia:"
	@echo "  make preprocess         - Unduh & preprocess dataset IndoNLU SmSA untuk evaluasi"
	@echo "  make evaluate           - Evaluasi model pretrained taufiqdp/indonesian-sentiment & log ke MLflow"
	@echo "  make benchmark          - Uji latency (p50/p95/p99) & RAM (RSS) per panjang teks"
	@echo "  make build              - Build seluruh image Docker (multi-stage, non-root)"
	@echo "  make image-sizes        - Tampilkan ukuran image per service untuk laporan"
	@echo "  make push               - Push image ke GitHub Container Registry (GHCR)"
	@echo "  make deploy             - Terapkan manifest Kubernetes ke cluster minikube"
	@echo "  make deploy-monitoring  - Install kube-prometheus-stack via Helm & ServiceMonitor"
	@echo "  make verify             - Cek status pods, services, HPA, dan endpoints"
	@echo "  make self-heal          - Demonstrasi self-healing (kubectl delete pod)"
	@echo "  make port-forward       - Port-forward frontend ke http://localhost:8080"
	@echo "  make inspect-cgroups    - Baca file cgroup v2 (cpu.max, cpu.stat, memory.max) di pod inference"

preprocess:
	python3 ml/preprocess.py --raw-dir data/raw --processed-dir data/processed

evaluate:
	python3 ml/evaluate_indobert.py --data-dir data/processed --params params.yaml --output-dir models/indobert_pretrained

benchmark:
	python3 ml/benchmark_models.py --model-name taufiqdp/indonesian-sentiment --out-csv models/benchmark_pretrained.csv

build:
	docker build -t $(REGISTRY)-frontend:$(TAG) ./frontend
	docker build -t $(REGISTRY)-backend:$(TAG) ./backend
	docker build -t $(REGISTRY)-inference:$(TAG) ./inference

image-sizes:
	@docker images --format "table {{.Repository}}:{{.Tag}}\t{{.Size}}" | grep "sentimentflow" || true

push:
	docker push $(REGISTRY)-frontend:$(TAG)
	docker push $(REGISTRY)-backend:$(TAG)
	docker push $(REGISTRY)-inference:$(TAG)

deploy:
	kubectl apply -f k8s/00-namespace.yaml
	kubectl apply -f k8s/01-configmap.yaml
	kubectl apply -f k8s/02-secret.yaml
	kubectl apply -f k8s/03-pvc.yaml
	kubectl apply -f k8s/04-mlflow.yaml
	kubectl apply -f k8s/05-inference.yaml
	kubectl apply -f k8s/06-backend.yaml
	kubectl apply -f k8s/07-frontend.yaml
	kubectl apply -f k8s/08-hpa.yaml

deploy-monitoring:
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts || true
	helm repo update
	helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
		--namespace monitoring --create-namespace \
		-f k8s/monitoring/prometheus-values.yaml
	kubectl apply -f k8s/monitoring/servicemonitor.yaml

verify:
	kubectl get all,pvc,hpa -n $(NAMESPACE)
	kubectl top pods -n $(NAMESPACE) || true

self-heal:
	@POD=$$(kubectl get pods -n $(NAMESPACE) -l app=inference-service -o jsonpath='{.items[0].metadata.name}'); \
	echo "Menghapus pod $$POD untuk demonstrasi self-healing..."; \
	kubectl delete pod $$POD -n $(NAMESPACE); \
	kubectl get pods -n $(NAMESPACE) -l app=inference-service -w

port-forward:
	kubectl port-forward -n $(NAMESPACE) svc/frontend-service 8080:8080

inspect-cgroups:
	bash loadtest/inspect_cgroups.sh

clean:
	kubectl delete namespace $(NAMESPACE) --ignore-not-found=true
