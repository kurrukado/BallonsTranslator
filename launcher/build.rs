use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=app.rc");
    println!("cargo:rerun-if-changed=app.ico");

    let resource = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("app.res");
    let status = Command::new("rc.exe")
        .args(["/nologo", "/fo"])
        .arg(&resource)
        .arg("app.rc")
        .status()
        .expect("Run Cargo in a Visual Studio developer prompt with the Windows SDK installed");
    assert!(status.success(), "Could not compile the launcher icon");
    println!(
        "cargo:rustc-link-arg-bin=BalloonsTranslator={}",
        resource.display()
    );
}
