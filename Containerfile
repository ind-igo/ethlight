# Runtime image for the `ethlight` node; the binary is built outside the image.
FROM docker.io/library/ubuntu:24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY target/release/ethlight /usr/local/bin/ethlight
EXPOSE 8546
ENTRYPOINT ["/usr/local/bin/ethlight"]
