//! `ethlight-node`: reth's Ethereum node plus the ethlight tile server
//! (`docs/design.md` §5), in one process so tiles see the in-memory head.

use clap::Parser;
use ethlight_origin::{handle, Response};
use reth_ethereum::{
    cli::{chainspec::EthereumChainSpecParser, interface::Cli},
    node::{snap::EthereumBackfill, EthereumNode},
};
use std::{
    net::SocketAddr,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
    thread,
};

// Field names are clap ids, so they must not clash with reth's (`http`).
#[derive(Debug, clap::Args)]
#[command(next_help_heading = "ethlight")]
struct TileServer {
    /// Address of the tile HTTP server.
    #[arg(long = "ethlight.http", default_value = "127.0.0.1:8547")]
    ethlight_http: SocketAddr,
    /// Tile server threads: at most this many requests are served at once.
    #[arg(long = "ethlight.threads", default_value_t = 8)]
    ethlight_threads: usize,
}

fn main() {
    reth_ethereum::cli::sigsegv_handler::install();
    // Launched as stock `reth node` launches, then the tile server on its own threads.
    let run = Cli::<EthereumChainSpecParser, TileServer>::parse().run(async move |builder, ethlight| {
        let backfill = EthereumBackfill::new(builder.config());
        let node = builder.node(EthereumNode::default()).launch_with_debug_capabilities_and_backfill(backfill).await?;
        // shortcut: no connection or write deadlines, so slow clients can tie up
        // workers; fine behind a CDN or tunnel (spec §5), not exposed directly.
        let server = Arc::new(tiny_http::Server::http(ethlight.ethlight_http).map_err(std::io::Error::other)?);
        for _ in 0..ethlight.ethlight_threads.max(1) {
            let (server, provider) = (server.clone(), node.node.provider.clone());
            thread::spawn(move || {
                for req in server.incoming_requests() {
                    let url = req.url().to_owned();
                    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
                    // A panic answers 500 instead of shrinking the pool.
                    let r = catch_unwind(AssertUnwindSafe(|| handle(&provider, path, query)))
                        .unwrap_or_else(|_| Response::error(500));
                    let mut res = tiny_http::Response::from_data(r.body).with_status_code(r.status);
                    for (k, v) in r.headers {
                        res.add_header(tiny_http::Header::from_bytes(k, v).expect("static header"));
                    }
                    let _ = req.respond(res);
                }
            });
        }
        node.wait_for_node_exit().await
    });
    if let Err(err) = run {
        eprintln!("Error: {err:?}");
        std::process::exit(1);
    }
}
