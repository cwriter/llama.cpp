#!/usr/bin/env python3
"""Report slow code in the GPU kernels of an AOT-built libggml-sycl.so.

  python3 kernel-lint.py build/bin/libggml-sycl.so [--source DIR] [--all] [--csv FILE]

Checks per kernel (rule: meaning):
  spill    registers spilled to scratch memory
  private  an array the compiler could not keep in registers
  call     a call left in the kernel (function not inlined, or an emulated operation)
  narrow   loads and stores of less than 4 bytes per lane: 8/16-bit elements, or data the compiler
           cannot assume to be 4-byte aligned
  single   loads of one element per lane that a block or vector load might replace
narrow and single count global memory messages, and only kernels with NARROW_MIN / SINGLE_MIN of them in a loop,
or twice as many in the whole kernel.

A comment in the sources under --source accepts a finding, best next to the kernel:
  // kernel-lint: allow narrow,single launch_fwht  # reason
The regex between the rules and the two spaces is searched in the demangled kernel name.
Exit code 1 if a kernel is reported that no annotation covers.
"""
import argparse, collections, concurrent.futures, csv, glob, mmap, os, re, struct, subprocess, sys

EM_INTELGT = 205
RULES = ("spill", "private", "call", "narrow", "single")
NARROW_MIN = 2
SINGLE_MIN = 4
OP_JMPI, OP_WHILE, OP_CALL, OP_GOTO, OP_SEND, OP_SENDC, OP_MATH, OP_DPAS = 0x20, 0x27, 0x2c, 0x2e, 0x31, 0x32, 0x38, 0x59
SFID_UGM = 15  # untyped global memory
CACHE_CONST = 9  # cache control ca.cc, which the compiler gives constant memory


def images(m):
    pos = m.find(b"\x7fELF\x02\x01")
    while pos >= 0:
        if struct.unpack_from("<H", m, pos + 18)[0] == EM_INTELGT:
            yield pos
        pos = m.find(b"\x7fELF\x02\x01", pos + 4)


def sections(m, o):
    shoff, = struct.unpack_from("<Q", m, o + 0x28)
    size, n, strndx = struct.unpack_from("<HHH", m, o + 0x3a)
    sec = [struct.unpack_from("<IIQQQQIIQQ", m, o + shoff + i * size) for i in range(n)]
    names = o + sec[strndx][4]
    for s in sec:
        yield m[names + s[0]:m.find(b"\0", names + s[0])].decode(), o + s[4], s[5]


def memory_kind(w):
    """"narrow", "single" or None for a 128-bit send instruction"""
    if w >> 92 & 15 != SFID_UGM or w >> 122 & 1:  # with a surface: scratch memory (rule private) or kernel arguments
        return None
    desc = (w >> 81 & 0x7ff) | (w >> 113 & 0x1ff) << 11  # the low 20 bits of the message descriptor
    op, dtype, vec = desc & 63, desc >> 9 & 7, desc >> 12 & 7
    if op in (0, 4) and dtype in (0, 1, 4, 5):  # load or store of d8, d16, d8u32, d16u32
        return "narrow"
    if op == 0 and vec == 0:
        # one dword for the whole thread from constant memory: a field of a captured struct
        return None if desc >> 15 & 1 and desc >> 16 & 15 == CACHE_CONST else "single"
    return None


def scan_text(code):
    """instruction counts of one kernel; compacted instructions take 8 bytes, the others 16"""
    n = collections.Counter()
    memory, loops = [], []
    i, end = 0, len(code) - 7
    while i < end:
        w = int.from_bytes(code[i:i + 4], "little")
        op, compact = w & 0x7f, w >> 29 & 1
        if op == 0:  # padding after the end of the kernel
            break
        n["inst"] += 1
        n[op] += 1
        if not compact:
            if op in (OP_SEND, OP_SENDC):
                kind = memory_kind(int.from_bytes(code[i:i + 16], "little"))
                if kind:
                    memory.append((i, kind))
            elif op in (OP_JMPI, OP_WHILE, OP_GOTO):
                jump, = struct.unpack_from("<i", code, i + 12)
                if jump < 0:
                    loops.append((i + jump, i))
        i += 8 if compact else 16
    for kind, least in ("narrow", NARROW_MIN), ("single", SINGLE_MIN):
        at = [a for a, k in memory if k == kind]
        in_loop = sum(any(lo <= a <= hi for lo, hi in loops) for a in at)
        n[kind] = len(at) if in_loop >= least or len(at) >= 2 * least else 0
        n[kind + "_loop"] = in_loop
    return n


def family(name):
    """the function that launches a kernel, without template arguments and without the wrappers around it"""
    if name.startswith("_ZTS"):  # c++filt cannot read it: the first two identifiers in it
        ids, end = [], 0
        for num in re.finditer(r"\d+", name):
            ident = name[num.end():num.end() + int(num[0])]
            if num.start() >= end and len(ident) == int(num[0]) and re.fullmatch(r"[A-Za-z_]\w{3,}", ident):
                ids.append(ident)
                end = num.end() + len(ident)
        return "/".join(ids[:2]) or name
    name = name.replace("(anonymous namespace)::", "")
    name = re.sub(r"^[\w:]*(RoundedRangeKernel\w*<[\w:]+<\d+(, \w+)?>, \d+|__pf_kernel_wrapper<[\w:]+<\d+>), ", "", name)
    name = re.sub(r"^[\w:]*__pf_kernel_wrapper<|^props_kernel<(lauch_kernel<&\()?", "", name)
    name = re.sub(r"^((void|auto|bool|int) )+", "", name)
    return re.split(r"::\{|[<(]", name)[0] or name


def scan(path, offsets):
    out = []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        for o in offsets:
            sec = {name: (a, l) for name, a, l in sections(m, o)}
            if ".ze_info" not in sec:
                continue
            a, l = sec[".ze_info"]
            for k in re.split(r"\n  - name: +", m[a:a + l].decode())[1:]:
                name = k.split("\n", 1)[0].strip()
                if "grf_count:" not in k or ".text." + name not in sec:
                    continue
                num = lambda key: sum(int(v) for v in re.findall(r"\b%s: +(\d+)" % key, k))
                ta, tl = sec[".text." + name]
                n = scan_text(m[ta:ta + tl])
                out.append(dict(name=name, simd=num("simd_size"), grf=num("grf_count"), inst=n["inst"],
                                spill=num("spill_size"), private=num("private_size"), call=n[OP_CALL],
                                narrow=n["narrow"], narrow_loop=n["narrow_loop"],
                                single=n["single"], single_loop=n["single_loop"],
                                send=n[OP_SEND] + n[OP_SENDC], dpas=n[OP_DPAS], math=n[OP_MATH]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library")
    ap.add_argument("--source", help="directory with the annotated sources")
    ap.add_argument("--all", action="store_true", help="print accepted kernels too")
    ap.add_argument("--csv", help="write every kernel's statistics")
    ap.add_argument("-j", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    with open(args.library, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        offs = list(images(m))
    if not offs:
        sys.exit("no GPU code found: build with GGML_SYCL_DEVICE_ARCH set")
    with concurrent.futures.ProcessPoolExecutor(args.j) as ex:
        kernels = [k for part in ex.map(scan, [args.library] * args.j, [offs[i::args.j] for i in range(args.j)]) for k in part]
    names = subprocess.run(["c++filt"], input="\n".join(k["name"] for k in kernels), text=True, capture_output=True).stdout.split("\n")
    for k, n in zip(kernels, names):
        k["name"] = n.removeprefix("typeinfo name for ")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, kernels[0].keys())
            w.writeheader()
            w.writerows(kernels)
    allow = []
    for path in sorted(glob.glob(os.path.join(args.source, "**", "*.[ch]pp"), recursive=True)) if args.source else []:
        for no, line in enumerate(open(path, encoding="utf-8"), 1):
            mark = re.search(r"// kernel-lint: allow (\S+) (.+?)  # (.+)", line)
            if mark:
                for rule in mark[1].split(","):
                    if rule not in RULES:
                        sys.exit(f"{path}:{no}: unknown rule {rule}")
                    allow.append((rule, re.compile(mark[2]), f"{path}:{no}"))
            elif "kernel-lint: allow" in line:
                sys.exit(f"{path}:{no}: expected // kernel-lint: allow <rule>[,<rule>] <regex>  # <reason>")
    for rule, rx, where in allow:
        if not any(k[rule] and rx.search(k["name"]) for k in kernels):
            print(f"{where}: unused kernel-lint annotation ({rule})")
    # one line per kernel family
    found = collections.defaultdict(list)
    for k in kernels:
        for r in RULES:
            if k[r] and (args.all or not any(r == ar and rx.search(k["name"]) for ar, rx, _ in allow)):
                found[r, family(k["name"])].append(k)
    for (r, fam), ks in sorted(found.items(), key=lambda e: (RULES.index(e[0][0]), -max(k[e[0][0]] for k in e[1]))):
        print(f"{r}: {fam}: {len(ks)} kernels, up to {max(k[r] for k in ks)}")
    print(f"{len(kernels)} kernels, {len(found)} findings")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
