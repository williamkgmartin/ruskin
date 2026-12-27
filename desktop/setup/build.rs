// RUSKIN_ROOTFS points at the image from ../image/build.sh. Without it the exe builds but cannot install.
use std::{env, fs, path::Path};
fn main() {
    println!("cargo:rerun-if-env-changed=RUSKIN_ROOTFS");
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("rootfs.tar.gz");
    match env::var("RUSKIN_ROOTFS") {
        Ok(p) => {
            println!("cargo:rerun-if-changed={p}");
            fs::copy(&p, &out).unwrap_or_else(|e| panic!("RUSKIN_ROOTFS {p}: {e}"));
        }
        Err(_) => fs::write(&out, b"").unwrap(),
    }
}
