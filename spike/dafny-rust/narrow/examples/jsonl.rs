//! One `{"kind", "input"}` per line in, one `{"ok": expected}` or `{"refused": why}` per line out.
use std::io::{BufRead, Write};

use serde_json::{json, Value};

#[path = "../tests/adapter/mod.rs"]
mod adapter;

fn main() -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let reply = serde_json::from_str::<Value>(&line)
            .map_err(|e| e.to_string())
            .and_then(|v| adapter::answer(adapter::string(&v["kind"])?, &v["input"]));
        let reply = match reply {
            Ok(v) => json!({ "ok": v }),
            Err(why) => json!({ "refused": why }),
        };
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}
