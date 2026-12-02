#!/bin/sh
# `cargo generate-rpm --auto-req packaging/rpm-requires.sh`: the package's
# requirements from its files' own libraries (readelf's NEEDED entries) as rpm
# capabilities, e.g. `libwebkit2gtk-4.1.so.0()(64bit)`, and the newest glibc
# symbol version used. cargo-generate-rpm's built-in way follows ldd's whole tree,
# which names the build system's library versions (Ubuntu's libicuuc.so.70).
# File names come on stdin, one per line.
files=$(cat)
for f in $files; do
    [ -f "$f" ] || continue
    readelf -d "$f" 2>/dev/null | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1()(64bit)/p'
    objdump -T "$f" 2>/dev/null | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -n 1 | sed 's/.*/libc.so.6(&)(64bit)/'
done | sort -u
