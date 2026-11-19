#!/usr/bin/env python3
"""
check_graph_files.py: low-memory sanity checks for a dense node-embedding
matrix (.npy) and a sparse adjacency matrix (.npz). The .npz can be either
scipy.sparse.save_npz output (csr/csc/coo) or an edge list with members
src.npy, dst.npy, optional weight.npy, and n.npy (node count).

Neither file is ever loaded whole. The .npy is read in fixed-size row chunks
straight from disk, and each array inside the .npz is streamed out of the zip
archive chunk by chunk (this works whether or not the archive is compressed,
and verifies every member's CRC-32 along the way). Memory use is roughly
10x --chunk-mb plus a few per-node arrays of ~8 bytes per node each
(about 2.5 MB apiece for 310K nodes). Only NumPy is required.

Usage:
    python check_graph_files.py embeddings.npy adjacency_matrix.npz [--chunk-mb 16]

Exit status is 0 if no check FAILed, 1 otherwise.
"""
import os

# Shared login node: keep any threaded math libraries to a single thread.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "FLEXIBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import hashlib
import math
import resource
import sys
import time
import zipfile

import numpy as np
from numpy.lib import format as npy_format

MASK64 = (1 << 64) - 1


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.fails = 0
        self.warns = 0

    @staticmethod
    def _emit(tag, msg):
        print(f"  [{tag}] {msg}", flush=True)

    def ok(self, msg):
        self._emit("PASS", msg)

    def info(self, msg):
        self._emit("INFO", msg)

    def warn(self, msg):
        self.warns += 1
        self._emit("WARN", msg)

    def fail(self, msg):
        self.fails += 1
        self._emit("FAIL", msg)


class Progress:
    """Percent-done indicator on stderr, shown only when attached to a terminal."""

    def __init__(self, label, total):
        self.label, self.total, self.last = label, max(int(total), 1), 0.0
        self.enabled = sys.stderr.isatty()

    def update(self, done):
        now = time.time()
        if self.enabled and now - self.last > 1.0:
            self.last = now
            print(f"\r    {self.label}: {100.0 * done / self.total:5.1f}%",
                  end="", file=sys.stderr, flush=True)

    def close(self):
        if self.enabled:
            print("\r" + " " * 50 + "\r", end="", file=sys.stderr, flush=True)


def human(nbytes):
    size = float(nbytes)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size) < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def examples(idx, k=5):
    idx = np.asarray(idx)
    s = ", ".join(str(int(i)) for i in idx[:k])
    return s + (", ..." if len(idx) > k else "")


def read_npy_header(fp):
    """Parse a .npy header from a file-like object, leaving fp at the data."""
    version = npy_format.read_magic(fp)
    if version == (1, 0):
        return npy_format.read_array_header_1_0(fp)
    return npy_format.read_array_header_2_0(fp)


def iter_chunks(fp, dtype, count, chunk_elems, drop_cache_from=None):
    """Yield consecutive 1-D chunks (at most chunk_elems long) of a raw array of
    `count` elements read sequentially from fp. One buffer is reused, so each
    yielded array is only valid until the next one is requested."""
    if count == 0:
        return
    itemsize = dtype.itemsize
    buf = bytearray(min(count, chunk_elems) * itemsize)
    mv = memoryview(buf)
    done = 0
    while done < count:
        n = min(count - done, chunk_elems)
        nbytes = n * itemsize
        got = 0
        while got < nbytes:
            r = fp.readinto(mv[got:nbytes])
            if not r:
                raise EOFError(f"data ends early: expected {count:,} elements, "
                               f"got {done + got // itemsize:,}")
            got += r
        if drop_cache_from is not None:
            # Tell the kernel we won't reread these pages (ignored where unsupported).
            try:
                os.posix_fadvise(fp.fileno(), drop_cache_from + done * itemsize,
                                 nbytes, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        yield np.frombuffer(buf, dtype=dtype, count=n)
        done += n


def expect_eof(fp, label):
    # Reading to the end also makes zipfile verify the member's CRC-32.
    if fp.read(1):
        raise ValueError(f"{label} has more data than its header declares")


# -----------------------------------------------------------------------------
# Embeddings (.npy)
# -----------------------------------------------------------------------------
def check_embeddings(path, chunk_bytes, rep, dup_check=True):
    print(f"\n=== Embeddings: {path}")
    fsize = os.path.getsize(path)
    with open(path, "rb", buffering=0) as f:
        try:
            shape, fortran, dtype = read_npy_header(f)
        except Exception as e:
            rep.fail(f"cannot parse .npy header ({e}); is this really a .npy file?")
            return None
        offset = f.tell()
        rep.info(f"shape={shape}, dtype={dtype}, fortran_order={fortran}, "
                 f"file size {human(fsize)}")

        if len(shape) != 2:
            rep.fail(f"expected a 2-D matrix, got shape {shape}")
            return None
        n, d = (int(s) for s in shape)
        result = {"n": n, "d": d, "nonfinite": None, "zero": None}
        if dtype.kind != "f":
            rep.fail(f"dtype {dtype} is not floating point")
            return result
        if dtype.itemsize == 2:
            rep.ok("dtype is float16")
        else:
            rep.warn(f"dtype is {dtype}, expected float16")

        expected = offset + n * d * dtype.itemsize
        if fsize < expected:
            rep.fail(f"file is TRUNCATED: header implies {expected:,} bytes but the file has "
                     f"{fsize:,} ({expected - fsize:,} missing); skipping content checks")
            return result
        if fsize > expected:
            rep.warn(f"{fsize - expected:,} unexpected trailing bytes after the array data")
        else:
            rep.ok("file size matches the header exactly (not truncated)")
        if n == 0 or d == 0:
            rep.fail("matrix is empty")
            return result

        rows_per_chunk = max(1, chunk_bytes // (4 * d))  # sized for the float32 working copy
        if fortran:
            rep.warn("array is stored column-major (fortran_order=True); "
                     "reading rows through a memmap, which is slower")
            mm = np.load(path, mmap_mode="r")
            chunks = (np.ascontiguousarray(mm[r:r + rows_per_chunk])
                      for r in range(0, n, rows_per_chunk))
        else:
            f.seek(offset)
            chunks = (c.reshape(-1, d) for c in
                      iter_chunks(f, dtype, n * d, rows_per_chunk * d, drop_cache_from=offset))

        nonfinite = np.zeros(n, dtype=bool)
        zero = np.zeros(n, dtype=bool)
        hashes = np.empty(n, dtype=np.uint64) if dup_check else None
        n_nan = n_pinf = n_ninf = 0
        vmin, vmax, vsum, vsq = math.inf, -math.inf, 0.0, 0.0
        nmin, nmax, nsum, n_unit, n_good = math.inf, -math.inf, 0.0, 0, 0

        r0 = 0
        prog = Progress("embeddings", n)
        for x in chunks:
            k = x.shape[0]
            row_ok = np.isfinite(x).all(axis=1)
            if row_ok.all():
                good, good_idx = x.astype(np.float32), None
            else:
                nonfinite[r0:r0 + k] = ~row_ok
                n_nan += int(np.count_nonzero(np.isnan(x)))
                n_pinf += int(np.count_nonzero(np.isposinf(x)))
                n_ninf += int(np.count_nonzero(np.isneginf(x)))
                good_idx = np.flatnonzero(row_ok)
                good = x[good_idx].astype(np.float32)

            if len(good):  # value and norm statistics over fully finite rows
                sq = np.einsum("ij,ij->i", good, good)
                zi = np.flatnonzero(sq == 0)
                if len(zi):
                    zero[r0 + (zi if good_idx is None else good_idx[zi])] = True
                norms = np.sqrt(sq)
                vmin = min(vmin, float(good.min()))
                vmax = max(vmax, float(good.max()))
                vsum += float(good.sum(dtype=np.float64))
                vsq += float(sq.sum(dtype=np.float64))
                nmin = min(nmin, float(norms.min()))
                nmax = max(nmax, float(norms.max()))
                nsum += float(norms.sum(dtype=np.float64))
                n_unit += int(np.count_nonzero(np.abs(norms - 1.0) < 1e-2))
                n_good += len(good)
            del good

            if hashes is not None:
                for t in range(k):
                    digest = hashlib.blake2b(x[t].tobytes(), digest_size=8).digest()
                    hashes[r0 + t] = int.from_bytes(digest, "little")
            r0 += k
            prog.update(r0)
        prog.close()

    if r0 != n:
        rep.fail(f"read {r0:,} rows but the header says {n:,}")

    bad = np.flatnonzero(nonfinite)
    if len(bad):
        rep.fail(f"{len(bad):,} rows contain non-finite values ({n_nan:,} NaN, {n_pinf:,} +inf, "
                 f"{n_ninf:,} -inf); rows {examples(bad)}. In fp16, inf usually means a value "
                 f"above 65504 overflowed during the cast")
    else:
        rep.ok("no NaN or inf values")

    zrows = np.flatnonzero(zero)
    if len(zrows):
        rep.warn(f"{len(zrows):,} rows are all zeros; rows {examples(zrows)}")
    else:
        rep.ok("no all-zero rows")

    if n_good:
        cnt = n_good * d
        mean = vsum / cnt
        std = math.sqrt(max(vsq / cnt - mean * mean, 0.0))
        rep.info(f"values: min {vmin:.4g}, max {vmax:.4g}, mean {mean:.4g}, std {std:.4g}")
        nmean = nsum / n_good
        nstd = math.sqrt(max(vsq / n_good - nmean * nmean, 0.0))
        rep.info(f"row L2 norms: min {nmin:.4g}, max {nmax:.4g}, mean {nmean:.4g}, std {nstd:.4g}")
        if n_unit == n_good:
            rep.info("every finite row has unit L2 norm (looks L2-normalized)")

    if hashes is not None:
        _, counts = np.unique(hashes, return_counts=True)
        n_dup = int(n - len(counts))
        if n_dup:
            rep.warn(f"{n_dup:,} rows are exact copies of another row "
                     f"({int(np.count_nonzero(counts > 1)):,} distinct vectors repeated)")
        else:
            rep.ok("no duplicate rows")

    result["nonfinite"], result["zero"] = nonfinite, zero
    return result


# -----------------------------------------------------------------------------
# Adjacency (.npz)
# -----------------------------------------------------------------------------
_C0 = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)


def _mix64(z):
    """splitmix64 finalizer, in place on a uint64 array (arithmetic wraps mod 2**64)."""
    z += _C0
    z ^= z >> _S30
    z *= _C1
    z ^= z >> _S27
    z *= _C2
    z ^= z >> _S31
    return z


class EdgeStats:
    """Streaming per-entry statistics: degrees, self-loops and a symmetry checksum.

    sum over entries (i,j) of h(i,j) equals sum of h(j,i) (mod 2**64) exactly when
    the entry set equals its transpose, up to a ~2**-64 chance of a false pass.
    That lets us test A == A.T without holding A or A.T in memory."""

    def __init__(self, nrows, ncols, labels=("row", "col")):
        self.nrows, self.ncols = nrows, ncols
        self.labels = labels
        self.square = nrows == ncols
        self.out_deg = np.zeros(nrows, dtype=np.int64)
        self.in_deg = np.zeros(ncols, dtype=np.int64)
        self.entries = 0
        self.self_loops = 0
        self.upper = 0  # entries with i < j
        self.lower = 0  # entries with i > j
        self.h_fwd = 0
        self.h_rev = 0
        self._m = np.uint64(max(nrows, ncols))

    def add(self, i, j):
        """i, j: int64 arrays of in-range row and column indices."""
        if len(i) == 0:
            return
        self.entries += len(i)
        self.out_deg += np.bincount(i, minlength=self.nrows)
        self.in_deg += np.bincount(j, minlength=self.ncols)
        if not self.square:
            return
        self.self_loops += int(np.count_nonzero(i == j))
        self.upper += int(np.count_nonzero(i < j))
        self.lower += int(np.count_nonzero(i > j))
        iu, ju = i.astype(np.uint64), j.astype(np.uint64)
        key = iu * self._m
        key += ju
        self.h_fwd = (self.h_fwd + int(_mix64(key).sum(dtype=np.uint64))) & MASK64
        key = ju * self._m
        key += iu
        self.h_rev = (self.h_rev + int(_mix64(key).sum(dtype=np.uint64))) & MASK64


def read_small(zf, name, limit=256 << 20):
    size = zf.getinfo(name).file_size
    if size > limit:
        raise ValueError(f"{name} is unexpectedly large ({human(size)})")
    with zf.open(name) as f:
        return npy_format.read_array(f, allow_pickle=False)


def vector_header(zf, name):
    with zf.open(name) as f:
        shape, _, dtype = read_npy_header(f)
    if len(shape) != 1:
        raise ValueError(f"{name} should be 1-D but has shape {shape}")
    return int(shape[0]), dtype


EDGE_LIST_ALIASES = {
    "row": ("src", "source", "row", "u"),
    "col": ("dst", "target", "col", "v"),
    "data": ("weight", "weights", "data", "w", "values"),
    "size": ("n", "num_nodes", "n_nodes", "N", "shape"),
}


def _find_edge_list(names):
    """Map roles to member keys for an edge-list .npz, or None if it isn't one."""
    found = {role: next((a for a in aliases if a in names), None)
             for role, aliases in EDGE_LIST_ALIASES.items()}
    if found["row"] is None or found["col"] is None:
        return None
    return found


def check_adjacency(path, chunk_bytes, rep):
    print(f"\n=== Adjacency: {path}")
    rep.info(f"file size {human(os.path.getsize(path))}")
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        rep.fail(f"not a valid .npz (zip) archive: {e}")
        return None

    with zf:
        names = {}
        for zi in zf.infolist():
            key = zi.filename[:-4] if zi.filename.endswith(".npy") else zi.filename
            names[key] = zi.filename
            comp = {zipfile.ZIP_STORED: "stored", zipfile.ZIP_DEFLATED: "deflated"}.get(
                zi.compress_type, f"method {zi.compress_type}")
            rep.info(f"member {zi.filename:<13} {comp:<9} {human(zi.file_size):>10} "
                     f"({human(zi.compress_size)} on disk)")
        edge = None
        if "format" in names and "shape" in names:
            fmt = read_small(zf, names["format"]).item()
            fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
            shape = tuple(int(v) for v in read_small(zf, names["shape"]).ravel())
            rep.info(f"scipy.sparse layout: format={fmt}, shape={shape}")
        else:
            edge = _find_edge_list(names)
            if edge is None:
                rep.fail("unrecognized layout: expected scipy.sparse.save_npz members (format, "
                         "shape, ...) or an edge list (src, dst, [weight], n); "
                         f"found: {', '.join(names)}")
                return None
            if edge["size"] is None:
                rep.fail("edge list has no node-count member (looked for "
                         f"{', '.join(EDGE_LIST_ALIASES['size'])}), so its size is unknown")
                return None
            size = read_small(zf, names[edge["size"]]).ravel()
            if size.size == 1:
                shape = (int(size[0]), int(size[0]))
            elif size.size == 2:
                shape = (int(size[0]), int(size[1]))
            else:
                rep.fail(f"{edge['size']}.npy should hold a node count but has {size.size} values")
                return None
            fmt = "edgelist"
            weights = f"{edge['data']}.npy" if edge["data"] else "none"
            rep.info(f"edge-list layout: edges {edge['row']} -> {edge['col']}, weights {weights}, "
                     f"node count from {edge['size']}.npy, shape={shape}")
        if len(shape) != 2:
            rep.fail(f"expected a 2-D matrix, got shape {shape}")
            return None
        nrows, ncols = shape
        if nrows == ncols:
            rep.ok("matrix is square")
        else:
            rep.fail(f"matrix is not square ({nrows:,} x {ncols:,})")

        chunk_elems = max(1, chunk_bytes // 8)
        stats = None
        try:
            if fmt in ("csr", "csc"):
                stats, nnz = _check_compressed(zf, names, fmt, nrows, ncols, chunk_elems, rep)
                data_key = "data"
            elif fmt in ("coo", "edgelist"):
                keys = edge or {"row": "row", "col": "col",
                                "data": "data" if "data" in names else None}
                stats, nnz = _check_coo(zf, names, keys, nrows, ncols, chunk_elems, rep)
                data_key = keys["data"]
            else:
                rep.fail(f"format '{fmt}' is not supported by this script (only csr, csc, coo)")
                return {"shape": shape, "stats": None}
            if nnz is not None:
                if data_key:
                    _check_data(zf, names, data_key, nnz, chunk_elems, rep)
                else:
                    rep.info("no weight member, so every listed edge counts as a 1")
        except (zipfile.BadZipFile, EOFError, ValueError, OSError) as e:
            # Keep the shape so the size cross-check still runs.
            rep.fail(f"archive contents are damaged: {type(e).__name__}: {e}")
            return {"shape": shape, "stats": None}
        if stats is not None:
            _report_edge_stats(stats, rep)
    return {"shape": shape, "stats": stats}


def _check_compressed(zf, names, fmt, nrows, ncols, chunk_elems, rep):
    for key in ("indptr", "indices", "data"):
        if key not in names:
            rep.fail(f"{fmt} archive is missing {key}.npy")
            return None, None
    major_name = "row" if fmt == "csr" else "column"
    n_major, n_minor = (nrows, ncols) if fmt == "csr" else (ncols, nrows)
    nnz, idx_dtype = vector_header(zf, names["indices"])
    nnz_data, _ = vector_header(zf, names["data"])
    indptr = read_small(zf, names["indptr"])
    rep.info(f"nnz={nnz:,}, indices dtype {idx_dtype}, indptr dtype {indptr.dtype}")
    indptr = indptr.astype(np.int64, copy=False)

    ok = True
    if indptr.ndim != 1 or len(indptr) != n_major + 1:
        rep.fail(f"indptr has {indptr.size:,} entries, expected {n_major + 1:,}")
        ok = False
    else:
        if indptr[0] != 0:
            rep.fail(f"indptr[0] is {indptr[0]}, expected 0")
            ok = False
        if np.any(np.diff(indptr) < 0):
            rep.fail("indptr is not non-decreasing")
            ok = False
        if indptr[-1] != nnz:
            rep.fail(f"indptr[-1] = {indptr[-1]:,} but indices has {nnz:,} entries")
            ok = False
    if nnz_data != nnz:
        rep.fail(f"data has {nnz_data:,} entries but indices has {nnz:,}")
    if ok:
        rep.ok("indptr is well-formed and consistent with nnz")
    else:
        rep.warn("skipping per-edge checks because indptr is broken")

    stats = EdgeStats(nrows, ncols) if ok else None
    n_oob = n_dup = n_unsorted = 0
    prev_major = prev_minor = None
    pos = 0
    prog = Progress("indices", nnz)
    with zf.open(names["indices"]) as f:
        read_npy_header(f)
        for chunk in iter_chunks(f, idx_dtype, nnz, chunk_elems):
            c = chunk.astype(np.int64)
            m = len(c)
            oob = (c < 0) | (c >= n_minor)
            nb = int(np.count_nonzero(oob))
            n_oob += nb
            if stats is not None:
                major = np.searchsorted(indptr, np.arange(pos, pos + m), side="right") - 1
                same = major[1:] == major[:-1]
                step = np.diff(c)
                n_dup += int(np.count_nonzero(same & (step == 0)))
                n_unsorted += int(np.count_nonzero(same & (step < 0)))
                if prev_major is not None and major[0] == prev_major:
                    if c[0] == prev_minor:
                        n_dup += 1
                    elif c[0] < prev_minor:
                        n_unsorted += 1
                prev_major, prev_minor = int(major[-1]), int(c[-1])
                del same, step
                if nb:
                    keep = ~oob
                    major, c = major[keep], c[keep]
                stats.add(*((major, c) if fmt == "csr" else (c, major)))
            pos += m
            prog.update(pos)
        expect_eof(f, "indices.npy")
    prog.close()

    other = "column" if fmt == "csr" else "row"
    if n_oob:
        rep.fail(f"{n_oob:,} {other} indices are outside [0, {n_minor:,})")
    else:
        rep.ok(f"all {other} indices are in range")
    if stats is not None:
        if n_dup:
            rep.warn(f"{n_dup:,} duplicate entries within a {major_name}; scipy sums duplicates, "
                     f"so these become 2s and the matrix is no longer binary")
        if n_unsorted:
            rep.info(f"indices are unsorted within {major_name}s in {n_unsorted:,} places "
                     f"(harmless for scipy; duplicate detection above may be incomplete)")
        if not n_dup and not n_unsorted:
            rep.ok(f"indices sorted within each {major_name} with no duplicates (canonical format)")
    return stats, nnz


def _check_coo(zf, names, keys, nrows, ncols, chunk_elems, rep):
    """Coordinate lists: scipy COO (row/col/data) or an edge list (src/dst/weight)."""
    rk, ck, dk = keys["row"], keys["col"], keys["data"]
    for key in (rk, ck):
        if key not in names:
            rep.fail(f"archive is missing {key}.npy")
            return None, None
    nnz, rdt = vector_header(zf, names[rk])
    nnz_c, cdt = vector_header(zf, names[ck])
    rep.info(f"entries={nnz:,}, {rk} dtype {rdt}, {ck} dtype {cdt}")
    if nnz_c != nnz:
        rep.fail(f"{rk}.npy has {nnz:,} entries but {ck}.npy has {nnz_c:,}")
        return None, None
    if dk is not None:
        nnz_d, _ = vector_header(zf, names[dk])
        if nnz_d != nnz:
            rep.fail(f"{dk}.npy has {nnz_d:,} entries but {rk}/{ck} have {nnz:,}")

    stats = EdgeStats(nrows, ncols, labels=(rk, ck))
    n_oob = n_dup = n_unsorted = 0
    prev = None
    pos = 0
    prog = Progress(f"{rk}/{ck}", nnz)
    with zf.open(names[rk]) as fr, zf.open(names[ck]) as fc:
        read_npy_header(fr)
        read_npy_header(fc)
        for r, c in zip(iter_chunks(fr, rdt, nnz, chunk_elems),
                        iter_chunks(fc, cdt, nnz, chunk_elems)):
            r, c = r.astype(np.int64), c.astype(np.int64)
            # If entries are in lexicographic (row, col) order, duplicates sit next to
            # each other, so comparing neighbours finds all of them exactly.
            dr, dc = np.diff(r), np.diff(c)
            n_dup += int(np.count_nonzero((dr == 0) & (dc == 0)))
            n_unsorted += int(np.count_nonzero((dr < 0) | ((dr == 0) & (dc < 0))))
            del dr, dc
            if prev is not None:
                pr, pc = prev
                if r[0] == pr and c[0] == pc:
                    n_dup += 1
                elif r[0] < pr or (r[0] == pr and c[0] < pc):
                    n_unsorted += 1
            prev = (int(r[-1]), int(c[-1]))

            oob = (r < 0) | (r >= nrows) | (c < 0) | (c >= ncols)
            nb = int(np.count_nonzero(oob))
            n_oob += nb
            if nb:
                keep = ~oob
                r, c = r[keep], c[keep]
            stats.add(r, c)
            pos += len(oob)
            prog.update(pos)
        expect_eof(fr, f"{rk}.npy")
        expect_eof(fc, f"{ck}.npy")
    prog.close()

    if n_oob:
        rep.fail(f"{n_oob:,} entries have {rk} or {ck} outside [0, {max(nrows, ncols):,}), "
                 f"i.e. they refer to nodes that don't exist")
    else:
        rep.ok(f"all {rk} and {ck} indices are in range")

    order = f"({rk}, {ck})"
    consequence = ("converting to a scipy matrix sums them into 2s, and they inflate "
                   "degree counts")
    if n_unsorted == 0:
        if n_dup:
            rep.warn(f"{n_dup:,} duplicate edges (exact count, since entries are sorted by "
                     f"{order}); {consequence}")
        else:
            rep.ok(f"entries are sorted by {order} with no duplicate edges")
    else:
        if n_dup:
            rep.warn(f"at least {n_dup:,} duplicate edges found next to each other; {consequence}")
        rep.info(f"entries are not sorted by {order}, so duplicate edges can only be "
                 f"partly checked without sorting the whole list")
    return stats, nnz


def _check_data(zf, names, key, nnz, chunk_elems, rep):
    n_data, dt = vector_header(zf, names[key])
    if n_data != nnz:
        return  # already reported
    n_not_one = n_zero = 0
    prog = Progress(key, nnz)
    done = 0
    with zf.open(names[key]) as f:
        read_npy_header(f)
        for chunk in iter_chunks(f, dt, nnz, chunk_elems):
            n_not_one += int(np.count_nonzero(chunk != 1))
            n_zero += int(np.count_nonzero(chunk == 0))
            done += len(chunk)
            prog.update(done)
        expect_eof(f, f"{key}.npy")
    prog.close()

    if n_not_one == 0:
        rep.ok(f"all {nnz:,} values in {key}.npy are 1 (binary); dtype {dt}")
    elif n_not_one == n_zero:
        rep.warn(f"{n_zero:,} values in {key}.npy are 0 (still binary, but those entries count "
                 f"as edges in the degree statistics; drop them if they mean 'no edge')")
    else:
        extra = f" ({n_zero:,} zeros as well)" if n_zero else ""
        rep.fail(f"{n_not_one - n_zero:,} values in {key}.npy are neither 0 nor 1, so the "
                 f"matrix is not binary{extra}")


def _report_edge_stats(stats, rep):
    n = stats.nrows
    if n == 0:
        return
    a, b = stats.labels
    density = stats.entries / max(stats.nrows * stats.ncols, 1)
    rep.info(f"stored entries: {stats.entries:,} (avg {stats.entries / n:.2f} per node, "
             f"density {density:.3g})")
    # Every non-loop entry on one side of the diagonal: each undirected edge stored once.
    triangular = (stats.square and stats.upper + stats.lower > 0
                  and (stats.upper == 0 or stats.lower == 0))
    if triangular:
        deg, deg_label = stats.out_deg + stats.in_deg, "undirected degree (out + in)"
    else:
        deg, deg_label = stats.out_deg, "out-degree"
    rep.info(f"{deg_label}: min {deg.min():,}, median {np.median(deg):g}, "
             f"mean {deg.mean():.2f}, max {deg.max():,}")
    if not stats.square:
        return
    iso = np.flatnonzero((stats.out_deg == 0) & (stats.in_deg == 0))
    if len(iso):
        rep.info(f"{len(iso):,} isolated nodes ({100.0 * len(iso) / n:.2f}%), e.g. {examples(iso)}")
    else:
        rep.info("no isolated nodes")
    rep.info(f"self-loops: {stats.self_loops:,}")

    if triangular:
        side = f"{a} < {b}" if stats.lower == 0 else f"{a} > {b}"
        rep.info(f"every non-loop edge has {side}: each undirected edge appears to be stored "
                 f"once, so A is triangular rather than symmetric. That's common for edge "
                 f"lists; add the reversed edges if your code expects both directions")
        return
    n_diff = int(np.count_nonzero(stats.out_deg != stats.in_deg))
    if n_diff == 0 and stats.h_fwd == stats.h_rev:
        rep.ok(f"symmetric: every edge ({a}, {b}) has its reverse (verified with a streaming "
               f"64-bit edge checksum)")
    elif n_diff:
        rep.warn(f"NOT symmetric: {n_diff:,} nodes have in-degree != out-degree "
                 f"(expected only if the graph is directed)")
    else:
        rep.warn("NOT symmetric: degrees match but some edges lack their reverse "
                 "(expected only if the graph is directed)")


# -----------------------------------------------------------------------------
# Cross-checks and main
# -----------------------------------------------------------------------------
def cross_check(emb, adj, rep):
    print("\n=== Cross-checks")
    if emb is None or adj is None:
        rep.fail("cannot compare sizes because one of the files could not be read")
        return
    n = emb["n"]
    nrows, ncols = adj["shape"]
    if n == nrows == ncols:
        rep.ok(f"sizes match: {n:,} embedding rows, {nrows:,} x {ncols:,} adjacency")
    else:
        rep.fail(f"SIZE MISMATCH: {n:,} embedding rows vs {nrows:,} x {ncols:,} adjacency")
        return
    stats = adj.get("stats")
    if stats is None:
        return
    connected = (stats.out_deg + stats.in_deg) > 0
    for label, mask in (("non-finite", emb["nonfinite"]), ("all-zero", emb["zero"])):
        if mask is None or not mask.any():
            continue
        hit = np.flatnonzero(mask & connected)
        if len(hit):
            rep.warn(f"{len(hit):,} nodes with {label} embeddings have edges; nodes {examples(hit)}")
        else:
            rep.info(f"all nodes with {label} embeddings are isolated in the graph")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("embeddings", help="dense .npy matrix, one row per node")
    ap.add_argument("adjacency", help="sparse .npz: scipy.sparse.save_npz output or an edge list "
                         "(src, dst, [weight], n)")
    ap.add_argument("--chunk-mb", type=float, default=16.0,
                    help="working chunk size in MB (default 16); peak memory is roughly 10x this")
    ap.add_argument("--no-dup-check", action="store_true",
                    help="skip the duplicate-row check on the embeddings")
    args = ap.parse_args()
    chunk_bytes = max(1 << 20, int(args.chunk_mb * (1 << 20)))

    t0 = time.time()
    rep = Report()
    print(f"numpy {np.__version__}, chunk size {human(chunk_bytes)}")

    emb = adj = None
    try:
        emb = check_embeddings(args.embeddings, chunk_bytes, rep, not args.no_dup_check)
    except Exception as e:
        rep.fail(f"embeddings check aborted: {type(e).__name__}: {e}")
    try:
        adj = check_adjacency(args.adjacency, chunk_bytes, rep)
    except Exception as e:
        rep.fail(f"adjacency check aborted: {type(e).__name__}: {e}")
    cross_check(emb, adj, rep)

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux
    print(f"\n=== Summary: {rep.fails} failed, {rep.warns} warnings "
          f"({time.time() - t0:.1f} s, peak memory {peak_mb:.0f} MB)")
    sys.exit(1 if rep.fails else 0)


if __name__ == "__main__":
    main()