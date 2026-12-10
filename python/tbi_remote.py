"""Minimal remote tabix (TBI+BGZF) region fetcher for GWAS Catalog harmonised files.
Fetches only the BGZF blocks covering the requested regions via HTTP Range requests.
"""
import struct, gzip, zlib, json, sys, urllib.request

CHUNK = 65536

def http_get(url, rng=None, timeout=120, retries=3):
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8'})
            if rng:
                req.add_header('Range', f'bytes={rng[0]}-{rng[1]}')
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            if a == retries - 1:
                raise
    return b''

def parse_tbi(data):
    raw = gzip.decompress(data)  # bgzf = concatenated gzip members; gzip handles it
    assert raw[:4] == b'TBI\x01', 'not TBI'
    off = 4
    i32 = lambda: struct.unpack_from('<i', raw, off)[0]
    n_ref = i32(); off += 4
    fmt, col_seq, col_beg, col_end, meta, skip, l_nm = struct.unpack_from('<7i', raw, off); off += 28
    names = raw[off:off + l_nm].split(b'\x00')[:-1]
    names = [n.decode() for n in names]; off += l_nm
    refs = {}
    for _ in range(n_ref):
        n_bin = i32(); off += 4
        bins = {}
        for _ in range(n_bin):
            b = struct.unpack_from('<I', raw, off)[0]; off += 4
            n_chunk = i32(); off += 4
            chunks = []
            for _ in range(n_chunk):
                s, e = struct.unpack_from('<QQ', raw, off); off += 16
                chunks.append((s, e))
            bins[b] = chunks
        n_intv = i32(); off += 4
        off += 8 * n_intv
        refs[names[len(refs)]] = bins
    return refs, (col_seq, col_beg)

def reg2bins(beg, end):
    end -= 1
    bins = [0]
    for k in range(1 + (beg >> 26), 1 + (end >> 26) + 1): bins.append(k)
    for k in range(9 + (beg >> 23), 9 + (end >> 23) + 1): bins.append(k)
    for k in range(73 + (beg >> 20), 73 + (end >> 20) + 1): bins.append(k)
    for k in range(585 + (beg >> 17), 585 + (end >> 17) + 1): bins.append(k)
    for k in range(4681 + (beg >> 14), 4681 + (end >> 14) + 1): bins.append(k)
    return set(bins)

def bgzf_decompress_blocks(buf, first_voff):
    """buf starts at block boundary (first_voff>>16). Returns (text_bytes, offset_of_first_block)."""
    out = bytearray()
    pos = 0
    while pos + 18 <= len(buf):
        if buf[pos:pos+2] != b'\x1f\x8b':
            break
        bsize = struct.unpack_from('<H', buf, pos + 16)[0] + 1
        if pos + bsize > len(buf):
            break
        d = zlib.decompressobj(-15)
        out += d.decompress(buf[pos+18:pos+bsize-8])
        pos += bsize
    return bytes(out)

def fetch_region(base_url, refs, chrom, beg, end, window=200000):
    """beg,end are 1-based positions; fetches window around [beg,end]."""
    beg0 = max(0, beg - 1 - window)
    end0 = end + window
    bins = refs.get(str(chrom))
    if bins is None:
        return None
    want = reg2bins(beg0, end0)
    chunks = []
    for b in want:
        chunks += bins.get(b, [])
    if not chunks:
        return None
    # merge on disk block addresses
    spans = sorted(((s >> 16, (e >> 16) + 1) for s, e in chunks))
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    lines = []
    for s, e in merged:
        buf = http_get(base_url, (s, min(e * CHUNK - 1, s + (e - s) * CHUNK - 1)))
        raw = bgzf_decompress_blocks(buf, s << 16)
        # keep only bytes within virtual range loosely; then filter by position later
        lines += raw.split(b'\n')
    return [l.decode('utf-8', 'ignore') for l in lines if l.strip()]

def get_header(base_url):
    buf = http_get(base_url, (0, CHUNK - 1))
    raw = bgzf_decompress_blocks(buf, 0)
    return raw.split(b'\n')[0].decode('utf-8', 'ignore')
