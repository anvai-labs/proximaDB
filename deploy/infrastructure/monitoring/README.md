# Monitoring example

`prometheus-operator-values.yaml` holds values for the community chart `kube-prometheus-stack`:
Prometheus, Grafana and Alertmanager. Read it before use: storage class, labels and alert targets are
examples.

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm install prometheus prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  -f deploy/infrastructure/monitoring/prometheus-operator-values.yaml
```

ProximaDB answers its metrics in the Prometheus format at `/metrics/prometheus` on port 5678. Take
metric names from that answer, not from a list: a rule on a name the server does not export never
fires. This folder ships no dashboards.
