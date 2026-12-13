# Multi-stage minimal headless Sculta HTTP microservice (< 5 MB final scratch image)
# syntax=docker/dockerfile:1
FROM rust:1.83-alpine AS builder
RUN apk add --no-cache musl-dev
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY grammar ./grammar
# Static CRT must apply only to the final target artifacts, not to host
# proc-macro dylibs: crt-static makes the dylib crate type unsupported on
# musl ("cannot produce proc-macro..."). Target-scoped RUSTFLAGS +
# an explicit --target keep proc-macros buildable for the host.
RUN case "$(uname -m)" in \
      aarch64) \
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="--remap-path-prefix=/root=/home -C target-feature=+crt-static" ; \
        export TARGET_TRIPLE=aarch64-unknown-linux-musl ;; \
      *) \
        export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="--remap-path-prefix=/root=/home -C target-feature=+crt-static" ; \
        export TARGET_TRIPLE=x86_64-unknown-linux-musl ;; \
    esac \
    && cargo build --locked --profile static-release --target "$TARGET_TRIPLE" -p sculta-server -p sculta-cli \
    && cp "target/$TARGET_TRIPLE/static-release/sculta-server" /sculta-server \
    && cp "target/$TARGET_TRIPLE/static-release/sculta" /sculta

FROM scratch
COPY --from=builder /sculta-server /sculta-server
COPY --from=builder /sculta /sculta
ENV SCULTA_BIND=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/sculta-server"]
