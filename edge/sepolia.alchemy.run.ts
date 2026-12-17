// Infrastructure for the live `ethlight` Sepolia origin:
//   Cloudflare:
//     - Private R2 bucket for finalized pack files & checkpoints
//     - Cloudflare Tunnel forwarding `ethlight-sepolia.indigo.foo` -> `http://127.0.0.1:8546`
//       (keeps `fafo-0` UFW 100% closed / Tailscale-only, zero public ports exposed)
//     - Proxied CNAME record (`ethlight-sepolia.indigo.foo` -> `<tunnelId>.cfargotunnel.com`)
//     - Cache Rules caching `/v1/*`, `/head/*` and `/healthz` respecting origin `Cache-Control`
//     - An assets-only Worker serving the page (`/`, `/app.js`, `/evm.wasm`) from `edge/sepolia`,
//       so page loads never reach fafo-0
//   Kubernetes (fafo-0 k3s via $KUBECONFIG / ~/.kube/config):
//     - Namespace `ethlight`
//     - Secret `ethlight-tunnel` (wired directly from `SepoliaTunnel.token`, kept redacted in state)
//     - Service `ethlight-sepolia` (`ClusterIP` on port 8546)
//     - Deployment `ethlight-sepolia` (single-writer `replicas: 1`, `Recreate` strategy,
//       `ethlight` + `cloudflared` sidecar sharing localhost, hostPath NVMe state at
//       `/home/indigo/state/ethlight-sepolia`)
//     - Secret `ethlight-sepolia-s3` (the bucket's S3 credentials, read from `edge/.env`)
//
// Deploy: `scripts/deploy-sepolia.sh` (builds the image on fafo-0, then `alchemy deploy`).
// Never change the live deployment any other way; see AGENTS.md.
import * as Alchemy from "alchemy";
import * as Output from "alchemy/Output";
import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Kubernetes from "@alchemy.run/kubernetes";
import * as Config from "effect/Config";
import * as Effect from "effect/Effect";
import * as Layer from "effect/Layer";

const ZONE = "indigo.foo";
const ZONE_ID = "1e180675d82830609be196cf4504da2b";
const ETHLIGHT_HOST = `ethlight-sepolia.${ZONE}`;

const K8S_NAMESPACE = "ethlight";
const SEPOLIA_APP = "ethlight-sepolia";
// The deploy script tags each image with its commit, so a new build changes the Deployment
// and rolls the pod.
const SEPOLIA_IMAGE = `localhost/ethlight:${process.env.ETHLIGHT_IMAGE_TAG ?? "sepolia"}`;
const CLOUDFLARED_IMAGE = "cloudflare/cloudflared:2026.11.2";

export default Alchemy.Stack(
  "ethlight-sepolia",
  {
    providers: Layer.mergeAll(Cloudflare.providers(), Kubernetes.providers()),
    state: Cloudflare.state(),
  },
  Effect.gen(function* () {
    const { accountId } = yield* yield* Cloudflare.CloudflareEnvironment;

    // Durable Tier-2 pack store for finalized state & checkpoints (private; S3 SigV4 only).
    const bucket = yield* Cloudflare.R2.Bucket("SepoliaPacks", {
      name: SEPOLIA_APP,
      locationHint: "apac",
    });

    // The node's S3 credentials, from `edge/.env`: the key pair of the API token
    // `ethlight-sepolia-s3`, which reaches only the bucket's objects. It is made by hand with
    // `cf accounts tokens create`: the Alchemy login is not allowed to create API tokens.
    const s3AccessKeyId = yield* Config.Redacted("SEPOLIA_S3_ACCESS_KEY_ID");
    const s3SecretAccessKey = yield* Config.Redacted("SEPOLIA_S3_SECRET_ACCESS_KEY");
    const endpoint = Output.map(bucket.jurisdiction, (j) =>
      j === "default"
        ? `https://${accountId}.r2.cloudflarestorage.com`
        : `https://${accountId}.${j}.r2.cloudflarestorage.com`,
    );

    // Zero-open-port Cloudflare Tunnel terminating TLS at Cloudflare Edge -> pod localhost:8546.
    const tunnel = yield* Cloudflare.Tunnel.Tunnel("SepoliaTunnel", {
      name: SEPOLIA_APP,
      ingress: [
        { hostname: ETHLIGHT_HOST, service: "http://127.0.0.1:8546" },
        { service: "http_status:404" },
      ],
    });

    // Proxied CNAME routing `ethlight-sepolia.indigo.foo` through the tunnel.
    yield* Cloudflare.DNS.Record("SepoliaCname", {
      zoneId: ZONE_ID,
      name: ETHLIGHT_HOST,
      type: "CNAME",
      content: Output.map(tunnel.tunnelId, (id) => `${id}.cfargotunnel.com`),
      proxied: true,
    });

    // Cloudflare Cache Rules: cache extensionless `/v1/*` immutable tiles/headers/code
    // and `/head/*` light-client responses respecting origin `Cache-Control` ($0/req plain CDN).
    const zone = Cloudflare.Zone.Zone.lookup({ zoneId: ZONE_ID });
    yield* Cloudflare.Ruleset.Ruleset("SepoliaCacheRules", {
      name: `${SEPOLIA_APP}-cache`,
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
          description: "Share /healthz across viewers for its few-second origin Cache-Control",
          expression: `(http.host eq "${ETHLIGHT_HOST}" and http.request.uri.path eq "/healthz")`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
        {
          description: "Cache /head/* light-client responses respecting origin Cache-Control",
          expression: `(http.host eq "${ETHLIGHT_HOST}" and starts_with(http.request.uri.path, "/head/") and http.request.uri.path ne "/head/events")`,
          action: "set_cache_settings",
          actionParameters: {
            cache: true,
            edgeTtl: { mode: "respect_origin" },
            browserTtl: { mode: "respect_origin" },
          },
        },
      ],
    });

    // The page, served by Cloudflare from the files in `edge/sepolia`: no Worker code runs and
    // fafo-0 never sees these requests. Each route matches its exact path; every other path on
    // the host still goes through the tunnel to the node.
    // shortcut: routes cannot match a query string, so `/?checkpoint=…` is served by the node's
    // built-in copy of the page; move the checkpoint to `#checkpoint=` if those loads add up.
    yield* Cloudflare.Worker("SepoliaPage", {
      name: `${SEPOLIA_APP}-page`,
      assets: "./sepolia",
      routes: ["/", "/app.js", "/evm.wasm"].map((path) => ({
        pattern: `${ETHLIGHT_HOST}${path}`,
        zoneId: ZONE_ID,
      })),
    });

    // Kubernetes workloads on fafo-0 k3s (resolved dynamically from $KUBECONFIG / ~/.kube/config).
    const cluster = Kubernetes.KubeConfig({ architecture: "amd64" });

    const ns = yield* Kubernetes.Manifest("EthlightNamespace", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Namespace",
        metadata: {
          name: K8S_NAMESPACE,
          labels: { "app.kubernetes.io/part-of": "ethlight" },
        },
      },
    });

    // Tunnel connector token kept Redacted in Alchemy state; unwrapped only on the k8s API wire.
    const tunnelSecret = yield* Kubernetes.Manifest("SepoliaTunnelSecret", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Secret",
        metadata: {
          name: "ethlight-tunnel",
          namespace: ns.name,
        },
        type: "Opaque",
        stringData: {
          TUNNEL_TOKEN: tunnel.token,
        },
      },
    });

    const s3Secret = yield* Kubernetes.Manifest("SepoliaS3Secret", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Secret",
        metadata: { name: `${SEPOLIA_APP}-s3`, namespace: ns.name },
        type: "Opaque",
        stringData: {
          AWS_ACCESS_KEY_ID: s3AccessKeyId,
          AWS_SECRET_ACCESS_KEY: s3SecretAccessKey,
          ETHLIGHT_S3_BUCKET: bucket.bucketName,
          ETHLIGHT_S3_ENDPOINT: endpoint,
          ETHLIGHT_S3_REGION: "auto",
        },
      },
    });

    const service = yield* Kubernetes.Manifest("SepoliaService", {
      cluster,
      manifest: {
        apiVersion: "v1",
        kind: "Service",
        metadata: {
          name: SEPOLIA_APP,
          namespace: ns.name,
          labels: { app: SEPOLIA_APP },
        },
        spec: {
          type: "ClusterIP",
          selector: { app: SEPOLIA_APP },
          ports: [{ name: "http", port: 8546, targetPort: 8546, protocol: "TCP" }],
        },
      },
    });

    const deployment = yield* Kubernetes.Manifest("SepoliaDeployment", {
      cluster,
      manifest: {
        apiVersion: "apps/v1",
        kind: "Deployment",
        metadata: {
          name: SEPOLIA_APP,
          namespace: ns.name,
          labels: { app: SEPOLIA_APP },
        },
        spec: {
          replicas: 1,
          // Single-writer R2 manifest CAS origin: never run two pods concurrently during rollouts.
          strategy: { type: "Recreate" },
          selector: { matchLabels: { app: SEPOLIA_APP } },
          template: {
            metadata: {
              labels: { app: SEPOLIA_APP },
            },
            spec: {
              terminationGracePeriodSeconds: 30,
              containers: [
                {
                  name: "ethlight",
                  image: SEPOLIA_IMAGE,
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
                    "/var/lib/ethlight",
                  ],
                  ports: [{ name: "http", containerPort: 8546, protocol: "TCP" }],
                  envFrom: [{ secretRef: { name: s3Secret.name } }],
                  env: [
                    { name: "RUST_LOG", value: "info,ethlight=info" },
                    { name: "ETHLIGHT_LOG_FORMAT", value: "json" },
                  ],
                  volumeMounts: [{ name: "state", mountPath: "/var/lib/ethlight" }],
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
                    path: "/home/indigo/state/ethlight-sepolia",
                    type: "DirectoryOrCreate",
                  },
                },
              ],
            },
          },
        },
      },
    });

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
