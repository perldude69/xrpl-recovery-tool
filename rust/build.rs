use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    let out_dir = env::var("OUT_DIR").unwrap();
    let _dest_path = Path::new(&out_dir);

    // Only build HIP library if GPU feature is enabled
    if env::var("CARGO_FEATURE_GPU").is_ok() {
        println!("cargo:rerun-if-changed=hip_wrapper/");

        // Check if HIP is available
        let hipcc_output = Command::new("hipcc").arg("--version").output();

        match hipcc_output {
            Ok(output) if output.status.success() => {
                println!("cargo:warning=HIP compiler found, building GPU library...");

                // Build the HIP library
                let status = Command::new("make")
                    .current_dir("hip_wrapper")
                    .arg("clean")
                    .status()
                    .expect("Failed to run make clean");

                if !status.success() {
                    println!("cargo:warning=Failed to clean HIP wrapper");
                }

                let status = Command::new("make")
                    .current_dir("hip_wrapper")
                    .status()
                    .expect("Failed to run make");

                if status.success() {
                    println!("cargo:rustc-link-search=native=hip_wrapper");
                    println!("cargo:rustc-link-lib=static=gpu_hip");
                    // Don't link HIP libraries for now - we'll use C++ tool instead
                    // println!("cargo:rustc-link-lib=dylib=hiprtc");
                    // println!("cargo:rustc-link-lib=dylib=hip_hcc");
                    // println!("cargo:rustc-link-lib=dylib=hsa-runtime64");
                    // println!("cargo:rustc-link-lib=dylib=amdhip64");
                    println!(
                        "cargo:warning=HIP library built but not linked - using C++ tool approach"
                    );
                } else {
                    println!("cargo:warning=Failed to build HIP library, GPU support disabled");
                }
            }
            _ => {
                println!("cargo:warning=HIP compiler not found, GPU support disabled");
            }
        }
    }
}
