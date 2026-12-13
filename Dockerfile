FROM mcr.microsoft.com/dotnet/runtime:3.1-buster-slim AS legacy
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git python3 clang-18 llvm-18 lld-18 make perl zlib1g libunwind8 libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=legacy /usr/share/dotnet /usr/share/dotnet
COPY --from=legacy /usr/lib/x86_64-linux-gnu/libcrypto.so.1.1 /usr/lib/x86_64-linux-gnu/
COPY --from=legacy /usr/lib/x86_64-linux-gnu/libssl.so.1.1 /usr/lib/x86_64-linux-gnu/
ENV DOTNET_ROOT=/usr/share/dotnet DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1
RUN mkdir -p /opt/archive && curl -fL --retry 3 https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain/releases/download/v0.5.4/toolchain-llvm-18.tar.gz -o /tmp/sdk.tgz && echo '3c7cd5bb593ca74fa1c13fd59f3938dc0fc07985167f7275063019e63abe4526  /tmp/sdk.tgz' | sha256sum -c - && tar -xzf /tmp/sdk.tgz -C /opt/archive && rm /tmp/sdk.tgz && crt="$(find /opt/archive -path '*/lib/crt1.o' -print -quit)" && test -n "$crt" && ln -s "${crt%/lib/crt1.o}" /opt/ps4
ENV OO_PS4_TOOLCHAIN=/opt/ps4 PS4_CLANG=/usr/bin/clang-18 PS4_LLD=/usr/bin/ld.lld-18 PS4_AR=/usr/lib/llvm-18/bin/llvm-ar PS4_RANLIB=/usr/lib/llvm-18/bin/llvm-ranlib PS4_FSELF=/usr/local/bin/ps4-fself PS4_PKGTOOL=/opt/ps4/bin/linux/PkgTool.Core
RUN f="$(find /opt/ps4/bin/linux -type f -name 'create-fself*' -print -quit)" && test -n "$f" && chmod +x "$f" "$PS4_PKGTOOL" && ln -s "$f" "$PS4_FSELF" && "$PS4_PKGTOOL" sfo_new /tmp/check.sfo && test -s /tmp/check.sfo
