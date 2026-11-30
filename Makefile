PYTHON ?= python3
CARGO ?= cargo

.PHONY: build receipt

# Compile normally, then publish a content baseline only if this build created
# or changed the artifact (or an existing current receipt remains valid).
build: receipt

receipt:
	$(PYTHON) -I -S build-support/build_receipt.py --root . \
		--artifact target/release/iris \
		--input Cargo.toml --input Cargo.lock --input build.rs --input Makefile \
		--input .cargo/config.toml \
		--input build-support/app_version.py \
		--input build-support/app_version.rs \
		--input build-support/app_version_runtime.rs \
		--input tools/region_match.py \
		--directory src \
		--env RUSTFLAGS --env CARGO_ENCODED_RUSTFLAGS --env RUSTC \
		--env CARGO_BUILD_TARGET --env SOURCE_DATE_EPOCH \
		-- $(CARGO) build --release --bin iris
