#!/bin/sh
# Deploy the Sepolia origin to fafo-0 from this machine. Ships the committed HEAD (uncommitted
# changes are not deployed), builds the image on the host, then runs `alchemy deploy` through an
# SSH tunnel to the cluster API. Needs the `fafo-0` SSH alias and an Alchemy login.
# Extra arguments go to `alchemy deploy`.
set -eu
cd "$(dirname "$0")/../.."
HOST=fafo-0
DIR=repos/ethlight
# The image is tagged with what the node is built from, not the commit, so a page-only change
# leaves the running node alone (the page ships in the Worker). The node's built-in copy of the
# page can then lag the Worker's; it only answers `/?…` with a redirect to `/`, so that is fine.
TAG=$(git rev-parse HEAD:crates HEAD:Cargo.toml HEAD:Cargo.lock HEAD:.cargo HEAD:Containerfile |
  git hash-object --stdin | cut -c1-12)

# The page Worker uploads `edge/sepolia` from the working tree: refuse uncommitted page files.
if [ -n "$(git status --porcelain -- edge/sepolia)" ]; then
  echo "edge/sepolia has uncommitted changes; commit them first" >&2
  exit 1
fi

if ssh $HOST "sudo k3s ctr images ls -q name==localhost/ethlight:$TAG" | grep -q .; then
  echo "node image $TAG is already on $HOST; skipping the build"
else
  # `tar -m` stamps files with the current time, so cargo always rebuilds the workspace crates.
  git archive HEAD | ssh $HOST "mkdir -p $DIR && tar -xm -C $DIR"

  # The build is memory-capped so it cannot starve the running node or the rest of the host.
  ssh $HOST "cd $DIR &&
    systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 \
      nice ~/.cargo/bin/cargo build --release -p ethlight -j 2 &&
    podman build -q -t localhost/ethlight:$TAG . &&
    podman save localhost/ethlight:$TAG | sudo k3s ctr images import -"
fi

# Cluster credentials stay on the host: fetch them for this run only.
KUBECONFIG=$(mktemp)
SOCK=$(mktemp -u)
trap 'ssh -S "$SOCK" -O exit $HOST 2>/dev/null; rm -f "$KUBECONFIG"' EXIT
ssh $HOST sudo cat /etc/rancher/k3s/k3s.yaml | sed 's/:6443/:16443/' > "$KUBECONFIG"
ssh -f -N -M -S "$SOCK" -o ExitOnForwardFailure=yes -L 16443:127.0.0.1:6443 $HOST
export KUBECONFIG ETHLIGHT_IMAGE_TAG="$TAG"
cd edge && bun alchemy deploy sepolia.alchemy.run.ts "$@"
