# Example infrastructure for AWS

Example Terraform (a network and an EKS cluster) and a small Helm chart. It is a starting point, not a
supported deployment. The maintained chart is [`deploy/helm/proximadb`](../helm/proximadb), and
[`deploy/README.md`](../README.md) says how to run the server.

| Folder | Content |
|---|---|
| `terraform/modules/vpc`, `terraform/modules/eks` | The two modules |
| `terraform/environments/{dev,staging,production}` | One stack per environment, each with its `helm-values.yaml` |
| `helm/proximadb` | The small chart of this example |
| `monitoring` | Values for a Prometheus installation ([README](monitoring/README.md)) |
| `scripts/deploy-dev.sh` | Creates or destroys the `dev` environment |

```bash
cd deploy/infrastructure/terraform/environments/dev
terraform init
terraform plan      # read what it creates, and what that costs, before you apply it
```

Nothing in CI applies these files. [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) is the longer
walk-through of the same example. Run one server replica: distributed mode is Experimental.
