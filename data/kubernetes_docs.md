# Kubernetes Essentials — A Compact Reference

## 1. What is Kubernetes?
Kubernetes (often abbreviated as K8s) is an open-source container orchestration platform originally developed by Google and now maintained by the Cloud Native Computing Foundation (CNCF). It automates the deployment, scaling, networking, and management of containerized applications across a cluster of machines. Kubernetes abstracts away the underlying infrastructure so developers can focus on application logic, while operators get a unified declarative API for managing complex distributed workloads.

A Kubernetes cluster is composed of a control plane and one or more worker nodes. The control plane makes global decisions about the cluster (such as scheduling) and detects and responds to cluster events. Worker nodes run the actual application workloads inside containers.

## 2. Pods
A Pod is the smallest deployable unit in Kubernetes. A Pod represents a single instance of a running process in your cluster and can contain one or more tightly-coupled containers that share the same network namespace, IP address, and storage volumes. Containers within a Pod can communicate with each other using localhost. Pods are ephemeral by design: when a Pod dies, it is not resurrected — instead, a higher-level controller (such as a Deployment) creates a new Pod to replace it. Each Pod is assigned a unique IP address within the cluster, but this IP is not stable across restarts, which is why Services are used for stable networking.

## 3. Deployments
A Deployment is a higher-level abstraction that manages a set of identical Pods, called replicas. You declare the desired state (for example, "I want 3 replicas of my web server running version 1.2") and the Deployment controller continuously works to make the actual state match. Deployments support rolling updates (gradually replacing old Pods with new ones), rollbacks (reverting to a previous version), and self-healing (automatically replacing failed Pods). Under the hood, a Deployment creates and manages a ReplicaSet, which in turn manages the individual Pods. Most production workloads in Kubernetes are managed through Deployments rather than raw Pods.

## 4. Services
Because Pods are ephemeral and their IPs change, Kubernetes provides Services to give applications a stable network endpoint. A Service is a logical abstraction that defines a set of Pods (selected via labels) and a policy by which to access them. The three most common service types are:
- **ClusterIP** (default): exposes the Service on an internal cluster IP, reachable only from inside the cluster.
- **NodePort**: exposes the Service on the same static port on each node's IP, accessible from outside the cluster.
- **LoadBalancer**: provisions an external load balancer from the cloud provider (such as an AWS ELB or GCP Cloud Load Balancer) that routes traffic to the Service.
There is also a **Headless Service** (with `clusterIP: None`) which is used when you need direct DNS resolution to individual Pods, commonly used with StatefulSets.

## 5. Ingress
An Ingress is a Kubernetes resource that manages external HTTP and HTTPS access to Services within a cluster. Unlike a LoadBalancer Service (which exposes a single Service), an Ingress can route requests to multiple Services based on the hostname or URL path. It supports SSL/TLS termination, name-based virtual hosting, and path-based routing. An Ingress requires an Ingress Controller (such as NGINX Ingress Controller, Traefik, or HAProxy) to actually fulfill the Ingress rules — Kubernetes itself does not provide one by default.

## 6. ConfigMaps and Secrets
ConfigMaps and Secrets allow you to decouple configuration from container images.
- A **ConfigMap** stores non-confidential configuration data (for example, environment variables, configuration files, or command-line arguments) as key-value pairs. Pods can consume ConfigMaps as environment variables, command-line arguments, or files mounted into a volume.
- A **Secret** is similar to a ConfigMap but is intended for sensitive data such as passwords, OAuth tokens, and SSH keys. Secrets are stored base64-encoded by default; for true encryption you should enable encryption at rest in etcd and use a tool like Sealed Secrets, SOPS, or an external vault (such as HashiCorp Vault or AWS Secrets Manager) for production deployments.

## 7. Volumes and Persistent Storage
By default, containers have ephemeral filesystems — when a container restarts, its files are lost. Kubernetes Volumes solve this problem. There are two main concepts:
- **PersistentVolume (PV)**: a piece of storage in the cluster that has been provisioned by an administrator or dynamically using a StorageClass. PVs are cluster resources with a lifecycle independent of any individual Pod.
- **PersistentVolumeClaim (PVC)**: a request for storage by a user, similar to how a Pod consumes node resources. PVCs request specific size and access modes (ReadWriteOnce, ReadOnlyMany, ReadWriteMany).
A StorageClass allows administrators to describe the "classes" of storage they offer (for example, fast SSD vs. slow HDD), enabling dynamic provisioning of PVs when a PVC requests them.

## 8. Namespaces
Namespaces provide a mechanism for isolating groups of resources within a single cluster. They are useful in environments with many users spread across multiple teams or projects. Names of resources need to be unique within a namespace, but not across namespaces. The default namespace is called `default`, and there are also system namespaces such as `kube-system` (for Kubernetes components) and `kube-public` (readable by all users). Namespaces are also the scope for many Role-Based Access Control (RBAC) policies and ResourceQuotas.

## 9. Autoscaling
Kubernetes supports several types of autoscaling:
- **Horizontal Pod Autoscaler (HPA)**: scales the number of Pod replicas in a Deployment based on observed CPU utilization, memory, or custom metrics. For example, an HPA can be configured to scale a Deployment between 2 and 10 replicas based on average CPU usage of 70%.
- **Vertical Pod Autoscaler (VPA)**: automatically adjusts the CPU and memory requests and limits of containers based on usage. VPA is most useful for stateful workloads where horizontal scaling is harder.
- **Cluster Autoscaler**: adds or removes nodes from the cluster based on pending Pods. If Pods can't be scheduled due to resource constraints, the Cluster Autoscaler adds nodes; if nodes are underutilized, it removes them.

## 10. StatefulSets and DaemonSets
- **StatefulSet**: like a Deployment, but provides guarantees about the ordering and uniqueness of Pods. Each Pod gets a stable, unique network identifier (such as `web-0`, `web-1`) and stable persistent storage. StatefulSets are used for applications that require stable identities, such as databases (PostgreSQL, MongoDB) or distributed systems (Kafka, Cassandra).
- **DaemonSet**: ensures that a copy of a Pod runs on every node (or a subset of nodes selected via labels). Typical uses include node-level logging agents (Fluentd), monitoring agents (Prometheus Node Exporter), or networking components (CNI plugins, kube-proxy).

## 11. Health Checks: Probes
Kubernetes uses three types of probes to determine the health of containers:
- **Liveness probe**: detects whether a container is still running. If the liveness probe fails, Kubernetes kills the container and restarts it.
- **Readiness probe**: detects whether a container is ready to serve traffic. If the readiness probe fails, the Pod is removed from Service endpoints (so it stops receiving traffic) but is not restarted.
- **Startup probe**: used for slow-starting containers. While the startup probe is failing, the other probes are disabled. Once it succeeds, the liveness and readiness probes take over.
Probes can be implemented as HTTP GET requests, TCP socket checks, or arbitrary command executions inside the container.

## 12. RBAC and Security
Role-Based Access Control (RBAC) governs who can do what in a Kubernetes cluster. The main objects are:
- **Role / ClusterRole**: defines a set of permissions (for example, "can read Pods in namespace X"). Role is namespaced; ClusterRole is cluster-wide.
- **RoleBinding / ClusterRoleBinding**: grants the permissions defined in a Role/ClusterRole to a user, group, or ServiceAccount.
Other key security primitives include NetworkPolicies (firewall-like rules for Pod-to-Pod traffic), PodSecurityAdmission (enforces baseline/restricted security standards on Pods), and SecurityContexts (configure user IDs, capabilities, and read-only filesystems for containers).
