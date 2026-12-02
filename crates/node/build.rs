use std::path::Path;

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let root = Path::new(&manifest_dir).join("../..");
    let index_html = root.join("edge/sepolia/index.html");
    let app_js = root.join("edge/sepolia/app.js");
    let evm_wasm = root.join("edge/sepolia/evm.wasm");

    println!("cargo:rerun-if-changed={}", index_html.display());
    println!("cargo:rerun-if-changed={}", app_js.display());
    println!("cargo:rerun-if-changed={}", evm_wasm.display());

    let Ok(app_mtime) = std::fs::metadata(&app_js).and_then(|m| m.modified()) else {
        return;
    };
    for src in ["edge/page/live.ts", "edge/page/client.ts", "edge/page/head.ts", "edge/page/evm.ts"] {
        let path = root.join(src);
        println!("cargo:rerun-if-changed={}", path.display());
        if let Ok(src_mtime) = std::fs::metadata(&path).and_then(|m| m.modified()) {
            if src_mtime
                .duration_since(app_mtime)
                .is_ok_and(|d| d.as_secs() > 2)
            {
                println!(
                    "cargo:warning={src} is newer than edge/sepolia/app.js — rebuild bundle with: bun build edge/page/live.ts --outfile edge/sepolia/app.js --minify --target browser"
                );
            }
        }
    }
}
