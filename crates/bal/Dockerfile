# Minimal runtime container for `ethlight-bal`.
# Build context is expected to contain the compiled `ethlight-bal` binary
# (built on Ubuntu 24.04 x86_64 via `cargo build --release -p ethlight-bal --bin ethlight-bal`).
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY ethlight-bal /usr/local/bin/ethlight-bal

EXPOSE 8546
ENTRYPOINT ["/usr/local/bin/ethlight-bal"]
