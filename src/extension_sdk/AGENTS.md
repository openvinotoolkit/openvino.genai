# extension_sdk (SPI between libopenvino_genai and GenAI extensions)

Header-only SDK `openvino/genai/extension_sdk/*` (namespace `ov::genai::extension_sdk`) plus the consistency tests of the
host layer (`tests/`: mock extensions, host tests, Python tests) and `tools/check_purity.py`.

Rules (G1-G3, G14, G17 of design v4):
- Only add to existing genai files (whitelist in `tools/check_purity.py`). Top level public headers and existing
  `src/cpp/src/**` files: zero changes, except `src/cpp/src/utils.cpp` (`extract_extensions_to_core` calls
  `dev::add_extension`). New public symbols only in `ov::genai::dev::`.
- Inside one `spi_major` virtual interfaces only grow at the end of the vtable, C structs only at the end (the manifest has
  no size field: the host reads it whole). Handshake: `spi_major` equal, extension `spi_minor` <= host, `abi_tag` equal.
- The host (`src/cpp/src/extension_host`) never includes the OpenVINO Runtime extension developer API
  (`openvino/extension/dev/**`, `openvino/core/extension_abi.h`); only the SDK and OpenVINO public headers.
- The SDK is its own install component (`genai_extension_sdk`): not in `core_genai_dev`, not in the Python wheel.
