# Minimal runtime container for `ethlight`.
# Build context is expected to contain the compiled `ethlight` binary
# (built on Ubuntu 24.04 x86_64 via `cargo build --release -p ethlight --bin ethlight`).
FROM ubuntu:24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY ethlight /usr/local/bin/ethlight

EXPOSE 8546
ENTRYPOINT ["/usr/local/bin/ethlight"]
