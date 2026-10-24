#!/usr/bin/env python3
"""Pack the Qwen4-Exp n-gram (PLE / engram) table into one row-interleaved file.

The checkpoint stores the table as 128 shards, each split into a weight tensor
([rows, 80] U8: E2M1 pairs) and a scale tensor ([rows, 10] U8: E4M3 group-16
scales) that live far apart in the file, so every row costs two random reads.
This writes one file whose row r (global row = shard * rows_per_shard + local)
is the 80 payload bytes followed by the 10 scale bytes: 90 bytes, one read.

Nothing is decoded or requantized; the bytes are copied verbatim and a random
sample of rows is compared against the checkpoint afterwards.

usage: pack_qwen4exp_engrams.py <model_dir> <output_dir> [--max-shards N] [--verify-rows N]
"""
import hashlib, json, os, random, re, struct, sys, time

FORMAT = "strata-qwen4exp-ple-rows-v1"
CHUNK_ROWS = 1 << 19


def die(msg):
    print("error: " + msg, file=sys.stderr)
    sys.exit(1)


def main():
    args = sys.argv[1:]
    opts = {"--max-shards": None, "--verify-rows": "20000"}
    pos = []
    i = 0
    while i < len(args):
        if args[i] in opts:
            opts[args[i]] = args[i + 1]; i += 2
        else:
            pos.append(args[i]); i += 1
    if len(pos) != 2:
        die(__doc__.strip().splitlines()[-1])
    model, outdir = pos
    index_path = os.path.join(model, "model.safetensors.index.json")
    index_bytes = open(index_path, "rb").read()
    wmap = json.loads(index_bytes)["weight_map"]
    pat = re.compile(r"^(.*\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
    shards = {}
    for name in wmap:
        m = pat.match(name)
        if m:
            shards[int(m.group(2))] = m.group(1)
    if not shards:
        die("no ngram_embedding shards in " + index_path)
    n = len(shards)
    if sorted(shards) != list(range(n)):
        die("shard indices are not contiguous")
    if opts["--max-shards"]:
        n = min(n, int(opts["--max-shards"]))

    headers = {}

    def tensor(name):
        f = wmap[name]
        if f not in headers:
            with open(os.path.join(model, f), "rb") as fh:
                hl = struct.unpack("<Q", fh.read(8))[0]
                headers[f] = (8 + hl, json.loads(fh.read(hl)))
        base, hd = headers[f]
        t = hd[name]
        a, b = t["data_offsets"]
        return os.path.join(model, f), base + a, b - a, t["dtype"], t["shape"]

    plan = []
    rows_per_shard = None
    for s in range(n):
        pre = shards[s]
        wf, wo, wb, wdt, wsh = tensor(f"{pre}.shard_{s}.weight")
        sf, so, sb, sdt, ssh = tensor(f"{pre}.shard_{s}.weight_scale")
        if wdt != "U8" or sdt not in ("U8", "F8_E4M3") or len(wsh) != 2 or len(ssh) != 2:
            die(f"shard {s}: unexpected dtype/shape {wdt}{wsh} {sdt}{ssh}")
        if wsh[0] != ssh[0] or wsh[1] != 80 or ssh[1] != 10:
            die(f"shard {s}: expected [rows,80] + [rows,10], got {wsh} + {ssh}")
        if rows_per_shard is None:
            rows_per_shard = wsh[0]
        if wsh[0] != rows_per_shard:
            die("shards are not uniform")
        plan.append((wf, wo, sf, so, wsh[0]))
    rows = rows_per_shard * n
    RB = 90
    total = rows * RB

    os.makedirs(outdir, exist_ok=True)
    st = os.statvfs(outdir)
    free = st.f_bavail * st.f_frsize
    if free < total:
        die(f"{outdir} has {free} bytes free, need {total}")
    final = os.path.join(outdir, "ple_rows.bin")
    tmp = final + ".partial"
    print(f"packing {n} shards x {rows_per_shard} rows = {rows} rows, {total} bytes -> {final}", flush=True)

    fds = {}

    def fd(path):
        if path not in fds:
            fds[path] = os.open(path, os.O_RDONLY)
        return fds[path]

    def pread_exact(path, size, off):
        out = bytearray(size)
        mv = memoryview(out)
        got = 0
        while got < size:
            k = os.preadv(fd(path), [mv[got:]], off + got)
            if k <= 0:
                die(f"short read from {path}")
            got += k
        return out

    t0 = time.time()
    written = 0
    with open(tmp, "wb", buffering=0) as out:
        for s, (wf, wo, sf, so, r) in enumerate(plan):
            for c0 in range(0, r, CHUNK_ROWS):
                m = min(CHUNK_ROWS, r - c0)
                w = pread_exact(wf, m * 80, wo + c0 * 80)
                sc = pread_exact(sf, m * 10, so + c0 * 10)
                buf = bytearray(m * RB)
                for j in range(80):
                    buf[j::RB] = w[j::80]
                for j in range(10):
                    buf[80 + j::RB] = sc[j::10]
                mv = memoryview(buf)
                done = 0
                while done < len(buf):
                    done += out.write(mv[done:])
                written += len(buf)
                for path, off, ln in ((wf, wo + c0 * 80, m * 80), (sf, so + c0 * 10, m * 10)):
                    try:
                        os.posix_fadvise(fd(path), off, ln, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            el = time.time() - t0
            print(f"  shard {s + 1}/{n}  {written / 2**30:6.2f} GiB  {written / 2**20 / max(el, 1e-9):7.1f} MiB/s", flush=True)
        os.fsync(out.fileno())
    if os.path.getsize(tmp) != total:
        die("output size mismatch")

    # Verify a random sample against the checkpoint, reading the output cold.
    vn = min(int(opts["--verify-rows"]), rows)
    rng = random.Random(0x5EED)
    sample = sorted(rng.randrange(rows) for _ in range(vn)) + [0, rows - 1]
    ofd = os.open(tmp, os.O_RDONLY)
    try:
        os.posix_fadvise(ofd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    bad = 0
    for g in sample:
        s, local = divmod(g, rows_per_shard)
        wf, wo, sf, so, _ = plan[s]
        want = bytes(pread_exact(wf, 80, wo + local * 80)) + bytes(pread_exact(sf, 10, so + local * 10))
        got = os.pread(ofd, RB, g * RB)
        if got != want:
            bad += 1
            if bad <= 5:
                print(f"  MISMATCH at row {g}", file=sys.stderr)
    os.close(ofd)
    if bad:
        os.unlink(tmp)
        die(f"{bad} of {len(sample)} sampled rows differ from the checkpoint; output removed")
    print(f"verified {len(sample)} random rows byte-for-byte against the checkpoint", flush=True)

    manifest = {
        "format": FORMAT,
        "row_bytes": RB,
        "payload_bytes": 80,
        "scale_bytes": 10,
        "rows": rows,
        "rows_per_shard": rows_per_shard,
        "shards": n,
        "complete": n == len(shards),
        "tensor_prefix": shards[0],
        "checkpoint": os.path.abspath(model),
        "checkpoint_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "bytes": total,
    }
    os.replace(tmp, final)
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    os.sync()
    print(f"done in {time.time() - t0:.0f} s: {final}", flush=True)


if __name__ == "__main__":
    main()
