// With the "vulkan" feature: compile shaders/*.comp to SPIR-V with glslc
// ($GLSLC, else the Android NDK's, else glslc on PATH).
fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }
    let glslc = std::env::var("GLSLC").ok().or_else(|| {
        let home = std::env::var("HOME").ok()?;
        let ndk = std::fs::read_dir(format!("{home}/android-sdk/ndk")).ok()?.flatten().last()?.path();
        let p = ndk.join("shader-tools/linux-x86_64/glslc");
        p.exists().then(|| p.display().to_string())
    }).unwrap_or_else(|| "glslc".into());
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for e in std::fs::read_dir("shaders").unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "comp") {
            let spv = out.join(p.file_stem().unwrap()).with_extension("spv");
            let st = std::process::Command::new(&glslc).args(["-O", "--target-env=vulkan1.1"]).arg(&p).arg("-o").arg(&spv).status()
                .unwrap_or_else(|e| panic!("run {glslc}: {e} (set GLSLC)"));
            assert!(st.success(), "glslc failed on {}", p.display());
        }
    }
}
