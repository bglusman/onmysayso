// A checksum of the sources a crate was compiled from, shared by both build scripts. `onmysayso_policy` works out the
// same number from the files beside it, so a module left over from other sources is refused when it is imported.
use std::path::{Path, PathBuf};

fn files(dir: &Path, into: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a source directory") {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            files(&path, into);
        } else if path.extension().is_some_and(|e| e == "rs") {
            into.push(path);
        }
    }
}

// CRC-32 (the one of zlib).
fn crc(mut sum: u32, bytes: &[u8]) -> u32 {
    sum = !sum;
    for &b in bytes {
        sum ^= u32::from(b);
        for _ in 0..8 {
            sum = (sum >> 1) ^ (0xEDB8_8320 & (!(sum & 1)).wrapping_add(1));
        }
    }
    !sum
}

pub fn emit(root: &Path, parts: &[&str]) {
    let mut all = Vec::new();
    for part in parts {
        println!("cargo:rerun-if-changed={}", root.join(part).display());
        files(&root.join(part), &mut all);
    }
    let mut named: Vec<(String, PathBuf)> = all
        .into_iter()
        .map(|p| {
            let name = p.strip_prefix(root).expect("under the root");
            let name: Vec<_> = name.iter().map(|s| s.to_string_lossy().into_owned()).collect();
            (name.join("/"), p)
        })
        .collect();
    named.sort();
    let mut sum = 0;
    for (name, path) in named {
        let text = std::fs::read(path).expect("a source file");
        for piece in [name.as_bytes(), b"\0", &text, b"\0"] {
            sum = crc(sum, piece);
        }
    }
    println!("cargo:rustc-env=POLICY_SOURCES={sum:08x}");
}
