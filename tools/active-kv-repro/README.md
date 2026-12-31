# Reproduce active GPU K/V host placement

This is a Windows x64, single-sequence Qwen4 test on Intel Arc Pro B60 with U4 K/V and the published GPU plugin. It does not need LazyRig, the companion GPU patch, diagnostics, or the independent position-ID change.

## Inputs

- Use the [Intel OpenVINO INT4 IR snapshot](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov/tree/78cfc0cd7567ba7bb1d5b8823bb7de06d1ecde15). No model conversion is needed.
- Measurements use OpenVINO `0dda0d103e06786ae3c6568d533623f2434c5d0c`, GenAI `783664400ddab29a267ad46b00a9bec658e3fe6f` (published or with the placement diff applied), and Tokenizers `2d84b4541a2f991a56d10935f6499cbe5a17bb3a`. Report the actual commits if testing the draft on a newer base.
- Use VS 2022 x64 and CMake 3.26 or newer. Supply the OpenVINO SDK matching the chosen runtime. Build GenAI against it with `BUILD_TOKENIZERS=OFF`; use the matching published OpenVINO Tokenizers DLL at runtime. Use separate stock and patched DLL directories, with the same published OpenVINO GPU plugin and Tokenizers DLL in both.
- Use an idle GPU and sufficient system RAM and commit headroom. The measured system had 128 GiB RAM. Run one fresh process per arm; do not change a live runtime or bypass cache admission.

## Build the drivers

From this directory, configure with these paths. `GENAI_GENERATED_HEADERS` is the include root containing `openvino/genai/version.hpp` from the GenAI build. `GENAI_LIB` is the x64 `openvino_genai.lib` import library. The trace headers are build dependencies of the driver, not requirements of host placement; run in `plain` mode.

```powershell
cmake -S . -B build -G 'Visual Studio 17 2022' -A x64 `
  '-DOpenVINO_DIR=C:/path/to/openvino/cmake' `
  '-DGENAI_HEADERS=C:/path/to/genai/src/cpp/include' `
  '-DGENAI_GENERATED_HEADERS=C:/path/to/generated/include-root' `
  '-DGENAI_LIB=C:/path/to/openvino_genai.lib' `
  '-DJSON_HEADERS=C:/path/to/json/single_include' `
  '-DOPENCL_HEADERS=C:/path/to/OpenCL-Headers' `
  '-DCOMPUTE_RUNTIME_HEADERS=C:/path/to/compute-runtime'
cmake --build build --config Release --parallel 1
```

Header revisions: [nlohmann/json v3.11.3](https://github.com/nlohmann/json/tree/v3.11.3), [OpenCL-Headers 7bb4d0f](https://github.com/KhronosGroup/OpenCL-Headers/tree/7bb4d0f409b4f8087e1a978f67f508d6fe9f2e7f), and [compute-runtime 0215b82](https://github.com/intel/compute-runtime/tree/0215b82e098ccac5ffa630cbee36af4321e7e376) (`opencl/source/tracing` headers).

## Run stock and placement arms

Set `$Model` to the downloaded snapshot. Set `$Stock` and `$Patched` to separate directories containing copies of both drivers and the matching DLLs described above. Run `probe128.exe --list-gpus` and substitute the B60 device ID for `GPU.1` if needed. Keep `ledger.tmpl` in LF format.

```powershell
& "$Stock/probe128.exe" --prepare $Model ./ledger.tmpl 130560 ./near.txt
& "$Stock/probe512.exe" --prepare $Model ./ledger.tmpl 523776 ./full.txt
& "$Stock/probe128.exe"   $Model GPU.1 131072 0 plain 130560 512 default ./near.txt ./stock128.json
& "$Patched/probe128.exe" $Model GPU.1 131072 3 plain 130560 512 direct  ./near.txt ./host128.json
& "$Stock/probe512.exe"   $Model GPU.1 524288 0 plain 523776 512 default ./full.txt ./stock512.json
& "$Patched/probe512.exe" $Model GPU.1 524288 3 plain 523776 512 direct  ./full.txt ./host512.json
```

On the measured B60, the stock 512K request returned a nonzero exit at cache admission; the 3-pair request completed. Stop on other unexpected failures. The drivers validate tokenized input against the generated ID fixture and record output IDs, timing and memory. Compare the 128K output IDs across both arms and check that all successful runs have zero prefix hits and recall `AMBER FALCON 7391`.

Expected prompt SHA-256: `near.txt` `49fce14cb21f40a96f6013d75b6248eaef33e63618d6581a66556d0642e02876`; `full.txt` `fdef5ba2da22e5b127ac4debac1e08fd55c8371ac723b53e51199fcffcf5c748`.

PP is input tokens divided by native time to first output, including in-call embedding preparation. TG is 511 divided by time from output token 1 to 512. VRAM is sampled adapter-wide dedicated usage. A rejected request has no throughput.
