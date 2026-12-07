build:
	@cargo build --workspace

bench-m0:
	@cargo run --release -p qwen4-rs-mlx-bridge --example m0_bench

m1-generate:
	@cargo run --release -p qwen4-rs-model --example m1_generate -- $(MODEL_DIR) $(or $(MAX_TOKENS),128)

m2-mtp:
	@cargo run --release -p qwen4-rs-model --example m2_mtp_bench -- $(MODEL_DIR) $(TOKENIZER_JSON) $(or $(MAX_TOKENS),256) $(or $(DEPTHS),3,4,5)

m4-mxfp4:
	@cargo run --release -p qwen4-rs-model --example m4_mxfp4_nax_bench

m4-batch:
	@cargo run --release -p qwen4-rs-model --example bench_batch_decode -- $(MODEL_DIR) $(TOKENIZER_JSON) $(or $(STEPS),48)

web-install:
	@cd apps/web && pnpm install

web-dev:
	@cd apps/web && pnpm dev

web-build:
	@cd apps/web && pnpm build

build-cli: web-build
	@cargo build --release -p qwen4-rs-cli --bin qwen4

install: web-build
	@cargo install --path apps/cli --locked

package-release: build-cli
	@VERSION=$$(sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -n 1); \
	TARGET_DIR=$$(cargo metadata --no-deps --format-version 1 | python3 -c "import json,sys; print(json.load(sys.stdin)['target_directory'])"); \
	BIN="$$TARGET_DIR/release/qwen4"; \
	METALLIB=$$("$$BIN" doctor | sed -n 's/^  mlx\.metallib  : //p' | head -n 1); \
	if [ ! -f "$$METALLIB" ]; then echo "mlx.metallib not found via qwen4 doctor" >&2; exit 1; fi; \
	PKG="qwen4-v$$VERSION-aarch64-apple-darwin"; \
	STAGE="$$TARGET_DIR/release-dist/$$PKG"; \
	rm -rf "$$STAGE" "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$TARGET_DIR/release-dist/$$PKG.tar.gz.sha256"; \
	mkdir -p "$$STAGE"; \
	cp "$$BIN" "$$STAGE/qwen4"; \
	cp "$$METALLIB" "$$STAGE/mlx.metallib"; \
	cp README.md README.zh-CN.md LICENSE.md "$$STAGE/"; \
	chmod +x "$$STAGE/qwen4"; \
	tar -C "$$TARGET_DIR/release-dist" -czf "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$PKG"; \
	(cd "$$TARGET_DIR/release-dist" && shasum -a 256 "$$PKG.tar.gz" > "$$PKG.tar.gz.sha256"); \
	ls -lh "$$TARGET_DIR/release-dist/$$PKG.tar.gz" "$$TARGET_DIR/release-dist/$$PKG.tar.gz.sha256"

serve:
	@cargo run --release -p qwen4-rs-server -- \
		$(if $(CONFIG),--config $(CONFIG),) \
		$(if $(MODEL_DIR),--model-dir $(MODEL_DIR),) \
		$(if $(TOKENIZER),--tokenizer $(TOKENIZER),) \
		$(if $(LISTEN),--listen $(LISTEN),) \
		$(if $(WEB_DIR),--web-dir $(WEB_DIR),)

setup-mlx-0325:
	@if [ ! -d vendors/mlx-rs ]; then \
		mkdir -p vendors && \
		git clone --depth 1 https://github.com/oxiglade/mlx-rs.git vendors/mlx-rs && \
		git -C vendors/mlx-rs submodule update --init --depth 1 mlx-sys/src/mlx-c && \
		git -C vendors/mlx-rs/mlx-sys/src/mlx-c fetch --depth 1 origin main && \
		git -C vendors/mlx-rs/mlx-sys/src/mlx-c checkout 663004b70284 && \
		git -C vendors/mlx-rs apply $(CURDIR)/patches/mlx-rs-0.32.5.patch; \
	fi

check:
	@cargo check --workspace --all-targets --all-features

fmt:
	@cargo +nightly fmt --all

lint:
	@cargo +nightly fmt --all -- --check
	@cargo clippy --workspace --all-targets --all-features -- -D warnings

test:
	@cargo nextest run --workspace --all-features
	@cargo test --workspace --all-features --doc

audit:
	@cargo audit
	@cargo deny check

ci: lint test audit

doc-backend:
	@if command -v clade >/dev/null 2>&1 && clade auth status --json 2>/dev/null | grep -q '"origin"'; then \
		echo clade; \
	elif command -v clade >/dev/null 2>&1; then \
		echo "clade is installed but not logged in: run 'clade login' (or 'clade doctor')" >&2; \
		exit 1; \
	else \
		echo local; \
	fi

check-agent-sync:
	@cmp -s CLAUDE.md AGENTS.md || { \
		echo "AGENTS.md must stay in sync with CLAUDE.md"; \
		echo "Update both files with the same shared project instructions."; \
		exit 1; \
	}
	@tmp_dir=$$(mktemp -d); \
	trap 'rm -rf "$$tmp_dir"' EXIT; \
	cp -R .claude/skills "$$tmp_dir/expected-skills"; \
	find "$$tmp_dir/expected-skills" -name SKILL.md -exec perl -0pi -e 's/CLAUDE\.md/AGENTS.md/g; s/Claude/Codex/g; s/claude/codex/g' {} +; \
	diff -ru --exclude agents "$$tmp_dir/expected-skills" .agents/skills || { \
		echo "Codex skills must stay in sync with Claude skills after Claude-to-Codex renaming."; \
		echo "Update .claude/skills first, then mirror the shared content into .agents/skills."; \
		exit 1; \
	}

release:
	@cargo release tag --execute
	@git cliff -o CHANGELOG.md
	@git commit -a -n -m "Update CHANGELOG.md" || true
	@git push origin master
	@cargo release push --execute

update-submodule:
	@git submodule update --init --recursive --remote

.PHONY: build m4-mxfp4 m4-batch web-install web-dev web-build build-cli install package-release serve check fmt lint test audit ci doc-backend check-agent-sync release update-submodule
