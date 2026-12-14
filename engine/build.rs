use core::panic;
use std::{env, ffi::OsStr, fs::create_dir, path::Path, process::Command};
use walkdir::WalkDir;

fn main() {
    let shader_dir = Path::new("src/shaders");
    println!("cargo:rerun-if-changed=src/shaders/");

    let out_dir = env::var("OUT_DIR").unwrap();
    let output_dir = Path::new(&out_dir).join("shaders");
    let _ = std::fs::remove_dir_all(&output_dir);
    std::fs::create_dir_all(&output_dir).unwrap();

    for entry in WalkDir::new(shader_dir) {
        let entry = entry.unwrap();
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if path.extension().unwrap_or(OsStr::new("")) != "slang" {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        if path.extension().unwrap_or(OsStr::new("")) == "slang" {
            compile_slang(path);
        } else {
            println!(
                "unknown file in shaders dir: {}",
                path.file_name().unwrap().to_string_lossy()
            )
        }
    }
}

fn compile_slang(path: &Path) {
    let out_dir = env::var("OUT_DIR").unwrap();
    println!("Compiling {:?}", path);

    let output_dir = Path::new(&out_dir).join("shaders");
    create_dir(&output_dir).unwrap_or(());
    let filename = path.file_stem().unwrap().to_string_lossy();
    let output_path = output_dir.join(format!("{filename}.spv"));
    let reflect_path = output_dir.join(format!("{filename}.reflect.spv"));

    for (extra_flags, out) in [(&["-g2"][..], &output_path), (&[][..], &reflect_path)] {
        let result = Command::new("slangc")
            .args(extra_flags)
            .args([
                "-fvk-use-entrypoint-name",
                "-matrix-layout-column-major",
                "-target",
                "spirv",
                "-profile",
                "spirv_1_6",
                "-o",
                out.to_str().unwrap(),
                path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to run slangc — is it installed?");

        let stdout = String::from_utf8_lossy(&result.stdout);
        let stderr = String::from_utf8_lossy(&result.stderr);

        if !result.status.success() {
            eprintln!("{stdout}");
            eprintln!("{stderr}");
            panic!("slangc failed for {}", path.display());
        }

        for line in stdout.lines() {
            if line.to_uppercase().contains("WARNING") {
                println!("cargo:warning={line}");
            }
        }
    }
}
