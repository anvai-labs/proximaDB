{{/*
Expand the name of the chart.
*/}}
{{- define "proximadb.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "proximadb.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "proximadb.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "proximadb.labels" -}}
helm.sh/chart: {{ include "proximadb.chart" . }}
{{ include "proximadb.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "proximadb.selectorLabels" -}}
app.kubernetes.io/name: {{ include "proximadb.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "proximadb.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "proximadb.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Return the proper image name
*/}}
{{- define "proximadb.image" -}}
{{- $tag := default .Chart.AppVersion .Values.image.tag }}
{{- printf "%s:%s" .Values.image.repository $tag }}
{{- end }}

{{/*
Return the data directory path
*/}}
{{- define "proximadb.dataDir" -}}
{{- default "/data/proximadb" .Values.proximadb.storage.dataDir }}
{{- end }}

{{/*
Refuse value combinations that would put the WAL on an emptyDir, or start a
server that the WAL-mode volume check refuses (TD-METERDIR-1 step 13).
Emits nothing when the values are consistent.
*/}}
{{- define "proximadb.validateValues" -}}
{{- $store := .Values.proximadb.storage.objectStoreUrl -}}
{{- $mode := .Values.proximadb.storage.durabilityMode -}}
{{- if and $store (not (regexMatch "(?i)^[a-z][a-z0-9+.-]*://" $store)) -}}
{{- fail `proximadb.storage.objectStoreUrl must be an object-store URL with a scheme, such as "s3://bucket/proximadb/prod" or "az://container/prefix". Without a scheme it is a local directory: the catalog and the data would be written under the container's working directory and lost with the pod.` -}}
{{- end -}}
{{- if and $store (has (lower (splitList "://" $store | first)) (list "file")) -}}
{{- fail `proximadb.storage.objectStoreUrl must not use the file scheme: the value names the object store that holds the catalog and the data. For a deployment on local storage, leave it empty.` -}}
{{- end -}}
{{- if and $mode (not (has $mode (list "local_volume" "object_store_serverless"))) -}}
{{- fail (printf `proximadb.storage.durabilityMode is %q, which the server does not recognise: it must be "local_volume" or "object_store_serverless". The server ignores an unknown value and infers the mode.` $mode) -}}
{{- end -}}
{{- if and $store (not $mode) -}}
{{- fail `proximadb.storage.objectStoreUrl is set but proximadb.storage.durabilityMode is not. Set it: "local_volume" for compute that can mount a volume (EC2, EKS, ECS on EC2; the vector WAL on the data volume), or "object_store_serverless" for an object-store vector WAL (a data volume is still required). Left empty, the server infers the mode from the storage scheme and only warns when the vector WAL has no volume.` -}}
{{- end -}}
{{- if and $store (eq $mode "local_volume") (not .Values.persistence.enabled) -}}
{{- fail `proximadb.storage.durabilityMode is "local_volume" with storage.objectStoreUrl set, but persistence.enabled is false: the vector WAL would be written to an emptyDir and lost when the pod is replaced. Set persistence.enabled=true. The other mode needs the data volume too: under "object_store_serverless" it holds the relational WAL.` -}}
{{- end -}}
{{- if and $store (eq $mode "object_store_serverless") (not .Values.persistence.enabled) -}}
{{- fail `proximadb.storage.durabilityMode is "object_store_serverless" with storage.objectStoreUrl set, but persistence.enabled is false. The mode puts the vector WAL on the object store. It does not move the relational WAL, which holds the acknowledged writes of SQL and document tables and is written under the data directory. With persistence disabled that is an emptyDir, and those writes are lost when the pod is replaced. Set persistence.enabled=true.` -}}
{{- end -}}
{{- $id := .Values.proximadb.durableVolume.deploymentId -}}
{{- $control := .Values.proximadb.durableVolume.controlUrl -}}
{{- if and $store (or (eq $id nil) (empty (trim (toString $id))) (eq $control nil) (empty (trim (toString $control)))) -}}
{{- fail `Both object-store modes require proximadb.durableVolume.deploymentId and proximadb.durableVolume.controlUrl for the writer epoch. Use a stable deployment ID and a shared authority off the volume.` -}}
{{- end -}}
{{- end -}}
