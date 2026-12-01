// Infrastructure for the live `ethlight` Sepolia origin:
//   Cloudflare:
//     - Private R2 bucket (`ethlight-bal-sepolia`) for finalized pack files & checkpoints
//     - Cloudflare Tunnel forwarding `ethlight-sepolia.indigo.foo` -> `http://127.0.0.1:8546`
//       (keeps `fafo-0` UFW 100% closed / Tailscale-only, zero public ports exposed)
//     - Proxied CNAME record (`ethlight-sepolia.indigo.foo` -> `<tunnelId>.cfargotunnel.com`)
//     - Cache Rules caching `/v1/*` and `/head/*` respecting origin `Cache-Control` ($0/req CDN)
//   Kubernetes (fafo-0 k3s via $KUBECONFIG / ~/.kube/config):
//     - Namespace `ethlight-bal`
//     - Secret `ethlight-bal-tunnel` (wired directly from `BalSepoliaTunnel.token`, kept redacted in state)
//     - Service `ethlight-bal-sepolia` (`ClusterIP` on port 8546)
//     - Deployment `ethlight-bal-sepolia` (single-writer `replicas: 1`, `Recreate` strategy,
//       `ethlight-bal` + `cloudflared` sidecar sharing localhost, hostPath NVMe state at
//       `/home/indigo/state/ethlight-bal-sepolia`, S3 creds from pre-created Secret `ethlight-bal-s3`)
//
// Deploy: `KUBECONFIG=... bun alchemy deploy -c bal.alchemy.run.ts`
import * as Alchemy from "alchemy";
import * as Output from "alchemy/Output";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Kubernetes from "@alchemy.run/kubernetes";
import * as Effect from "effect/Effect";
import * as Layer from "effect/Layer";

const ZONE = "indigo.foo";
const ZONE_ID = "1e180675d82830609be196cf4504da2b";
const ETHLIGHT_HOST = `ethlight-sepolia.${ZONE}`;

const K8S_NAMESPACE = "ethlight-bal";
const BAL_APP = "ethlight-bal-sepolia";
const BAL_IMAGE = "localhost/ethlight-bal:sepolia";
const CLOUDFLARED_IMAGE = "cloudflare/cloudflared:2026.11.2";

export default Alchemy.Stack(
  "ethlight-bal",
  {
    providers: Layer.mergeAll(Cloudflare.providers(), Kubernetes.providers()),
    state: Cloudflare.state(),
  },
  Effect.gen(function* () {
    const { accountId } = yield* yield* Cloudflare.CloudflareEnvironment;

    // Durable Tier-2 pack store for finalized state & checkpoints (private; S3 SigV4 only).
    const bucket = yield* Cloudflare.R2.Bucket("BalSepolia", {
      name: "ethlight-bal-sepolia",
    });

    // Zero-open-port Cloudflare Tunnel terminating TLS at Cloudflare Edge -> pod localhost:8546.
    const tunnel = yield* Cloudflare.Tunnel.Tunnel("BalSepoliaTunnel", {
      name: "ethlight-bal-sepolia",
      ingress: [
        { hostname: ETHLIGHT_HOST, service: "http://127.0.0.1:8546" },
        { service: "http_status:404" },
      ],
    });

    // Proxied CNAME routing `ethlight-sepolia.indigo.foo` through the tunnel.
    yield* Cloudflare.DNS.Record("BalSepoliaCname", {
      zoneId: ZONE_ID,
      name: ETHLIGHT_HOST,
      type: "CNAME",
      content: Output.map(tunnel.tunnelId, (id) => `${id}.cfargotunnel.com`),
      proxied: true,
    });

    // Cloudflare Cache Rules: cache extensionless `/v1/*` immutable tiles/headers/code
    // and `/head/*` light-client responses respecting origin `Cache-Control` ($0/req plain CDN).
    const zone = Cloudflare.Zone.Zone.lookup({ zoneId: ZONE_ID });
    yield* Cloudflare.Ruleset.Ruleset("BalSepoliaCacheRules", {
      zone,
      phase: "http_request_cache_settings",
      description: "Cache immutable ethlight /v1/* tiles and /head/* responses",
      rules: [
        {
          description: "Cache immutable /v1/* tiles, headers, and bytecodes",
          expression: `(http.host eq "${ETHLIGHT_HOST}" and starts_with(http.request.uri.path, "/v1/"))`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
        {
          description: "Cache /head/* light-client responses respecting origin Cache-Control",
          expression: `(http.host eq "${ETHLIGHT_HOST}" and starts_with(http.request.uri.path, "/head/"))`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
      ],
    });

    // Kubernetes workloads on fafo-0 k3s (resolved dynamically from $KUBECONFIG / ~/.kube/config).
    const cluster = Kubernetes.KubeConfig({ architecture: "amd64" });

    const ns = yield* Kubernetes.Manifest("BalNamespace", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Namespace",
        metadata: {
          name: K8S_NAMESPACE,
          labels: { "app.kubernetes.io/part-of": "ethlight-bal" },
        },
      },
    });

    // Tunnel connector token kept Redacted in Alchemy state; unwrapped only on the k8s API wire.
    const tunnelSecret = yield* Kubernetes.Manifest("BalTunnelSecret", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Secret",
        metadata: {
          name: "ethlight-bal-tunnel",
          namespace: ns.name,
        },
        type: "Opaque",
        stringData: {
          TUNNEL_TOKEN: tunnel.token,
        },
      },
    });

    const service = yield* Kubernetes.Manifest("BalService", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Service",
        metadata: {
          name: BAL_APP,
          namespace: ns.name,
          labels: { app: BAL_APP },
        },
        spec: {
          type: "ClusterIP",
          selector: { app: BAL_APP },
          ports: [{ name: "http", port: 8546, targetPort: 8546, protocol: "TCP" }],
        },
      },
    });

    const deployment = yield* Kubernetes.Manifest("BalDeployment", {
      cluster,
      manifest: {
        apiVersion: "apps/v1",
        kind: "Deployment",
        metadata: {
          name: BAL_APP,
          namespace: ns.name,
          labels: { app: BAL_APP },
        },
        spec: {
          replicas: 1,
          // Single-writer R2 manifest CAS origin: never run two pods concurrently during rollouts.
          strategy: { type: "Recreate" },
          selector: { matchLabels: { app: BAL_APP } },
          template: {
            metadata: {
              labels: { app: BAL_APP },
            },
            spec: {
              terminationGracePeriodSeconds: 30,
              containers: [
                {
                  name: "ethlight-bal",
                  image: BAL_IMAGE,
                  imagePullPolicy: "IfNotPresent",
                  securityContext: {
                    runAsUser: 1000,
                    runAsGroup: 1000,
                    allowPrivilegeEscalation: false,
                  },
                  args: [
                    "serve",
                    "--compact",
                    "--network",
                    "sepolia",
                    "--beacon",
                    "https://lodestar-sepolia.chainsafe.io,https://ethereum-sepolia-beacon-api.publicnode.com",
                    "--checkpoint",
                    "0x4d68d438925ee6d4ba003a8e6cfa9972800cbc5c52e1fdf8970296ebca9ddc44",
                    "--listen",
                    "0.0.0.0:8546",
                    "--nvme-dir",
                    "/var/lib/ethlight-bal",
                  ],
                  ports: [{ name: "http", containerPort: 8546, protocol: "TCP" }],
                  // Bucket-scoped R2 credentials stored out-of-band in k8s Secret `ethlight-bal-s3`.
                  envFrom: [{ secretRef: { name: "ethlight-bal-s3" } }],
                  env: [{ name: "RUST_LOG", value: "info,ethlight_bal=info" }],
                  volumeMounts: [{ name: "state", mountPath: "/var/lib/ethlight-bal" }],
                  startupProbe: {
                    httpGet: { path: "/healthz", port: 8546 },
                    periodSeconds: 5,
                    failureThreshold: 60,
                  },
                  readinessProbe: {
                    httpGet: { path: "/healthz", port: 8546 },
                    periodSeconds: 15,
                    timeoutSeconds: 5,
                    failureThreshold: 3,
                  },
                  livenessProbe: {
                    httpGet: { path: "/healthz", port: 8546 },
                    periodSeconds: 30,
                    timeoutSeconds: 5,
                    failureThreshold: 5,
                  },
                  resources: {
                    requests: { cpu: "250m", memory: "1Gi" },
                    limits: { memory: "4Gi" },
                  },
                },
                {
                  name: "cloudflared",
                  image: CLOUDFLARED_IMAGE,
                  imagePullPolicy: "IfNotPresent",
                  args: ["tunnel", "--no-autoupdate", "run"],
                  envFrom: [{ secretRef: { name: tunnelSecret.name } }],
                  resources: {
                    requests: { cpu: "50m", memory: "64Mi" },
                    limits: { memory: "256Mi" },
                  },
                },
              ],
              volumes: [
                {
                  name: "state",
                  hostPath: {
                    path: "/home/indigo/state/ethlight-bal-sepolia",
                    type: "DirectoryOrCreate",
                  },
                },
              ],
            },
          },
        },
      },
    });

    const endpoint = Output.map(bucket.jurisdiction, (j) =>
      j === "default"
        ? `https://${accountId}.r2.cloudflarestorage.com`
        : `https://${accountId}.${j}.r2.cloudflarestorage.com`,
    );

    return {
      host: `https://${ETHLIGHT_HOST}`,
      bucketName: bucket.bucketName,
      endpoint,
      region: "auto",
      tunnelId: tunnel.tunnelId,
      namespace: ns.name,
      service: service.name,
      deployment: deployment.name,
    };
  }),
);
