#!/usr/bin/env python3
"""Report slow operations in the GPU kernels of an AOT-built libggml-sycl.so by source line.

  python3 kernel-lint.py build/bin/libggml-sycl.so --source ggml/src/ggml-sycl [--all] [--csv FILE]

The library needs line tables (GGML_SYCL_LINT=ON builds them) and llvm-symbolizer of the oneAPI compiler.

Rules, each for one operation:
  load8, load16, store8, store16  a global memory access of less than 4 bytes per lane: 8/16-bit elements, or data
                                  the compiler cannot assume to be 4-byte aligned
  load1    a load of one element per lane that a block or vector load might replace, if a loop has SINGLE_MIN of them
  call     a call left in the kernel: a function that was not inlined, or an emulated operation such as a division
  spill    registers spilled to scratch memory; reported at the first line of the kernel
  private  an array the compiler could not keep in registers; reported at the first line of the kernel

An operation belongs to the innermost line under --source that it was inlined from; if the compiler gives no line, to
the definition of the kernel, unless its body already has a finding of the rule. A comment at the end of that line,
or above it, accepts it. One comment names one rule, and several comments can stand above a line:
  // kernel-lint: load16  # f16 block scale, 2-byte aligned for an odd block index
  // kernel-lint: load16 x2  # two operations of the rule on the line
Above a function or a struct, this accepts every operation of the rule in its body:
  // kernel-lint-scope: load8  # packed 2-bit fields, one byte per lane
Anywhere in a file, this accepts every operation of the rule in it. It is meant for block decoders and fallbacks:
  // kernel-lint-file: load8  # packed 2-bit fields, one byte per lane
Exit code 1 if an operation is reported or an annotation is no longer needed.
"""
import argparse, collections, concurrent.futures, csv, glob, json, mmap, os, re, shutil, struct, subprocess, sys, tempfile

EM_X86_64, EM_INTELGT = 62, 205
ET_EXEC, SHT_RELA, SHT_NOBITS = 2, 4, 8
KERNEL_SPAN = 1 << 24
RULES = ("spill", "private", "call", "load8", "load16", "store8", "store16", "load1")
SINGLE_MIN = 4
OP_JMPI, OP_WHILE, OP_CALL, OP_GOTO, OP_SEND, OP_SENDC = 0x20, 0x27, 0x2c, 0x2e, 0x31, 0x32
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
    """the rule a 128-bit send instruction falls under, or None"""
    if w >> 92 & 15 != SFID_UGM or w >> 122 & 1:  # with a surface: scratch memory (rule private) or kernel arguments
        return None
    if not w >> 50 & 1 and w & 0x7f and (w >> 81 & 63) == 0:  # a load to the null register: a prefetch
        return None
    desc = (w >> 81 & 0x7ff) | (w >> 113 & 0x1ff) << 11  # the low 20 bits of the message descriptor
    op, dtype, vec = desc & 63, desc >> 9 & 7, desc >> 12 & 7
    if op in (0, 4) and dtype in (0, 1, 4, 5):  # d8, d16, d8u32, d16u32
        return ("load" if op == 0 else "store") + ("8" if dtype in (0, 4) else "16")
    if op == 0 and vec == 0:
        # one dword for the whole thread from constant memory: a field of a captured struct
        return None if desc >> 15 & 1 and desc >> 16 & 15 == CACHE_CONST else "load1"
    return None


def scan_text(code):
    """[(address, rule)] of one kernel; compacted instructions take 8 bytes, the others 16"""
    found, loops = [], []
    i, end = 0, len(code) - 7
    while i < end:
        w = int.from_bytes(code[i:i + 4], "little")
        op, compact = w & 0x7f, w >> 29 & 1
        if op == 0:  # padding after the end of the kernel
            break
        if not compact:
            if op in (OP_SEND, OP_SENDC):
                kind = memory_kind(int.from_bytes(code[i:i + 16], "little"))
                if kind:
                    found.append((i, kind))
            elif op == OP_CALL:
                found.append((i, "call"))
            elif op in (OP_JMPI, OP_WHILE, OP_GOTO):
                jump, = struct.unpack_from("<i", code, i + 12)
                if jump < 0:
                    loops.append((i + jump, i))
        i += 8 if compact else 16
    ones = [a for a, r in found if r == "load1"]
    crowded = [l for l in loops if sum(l[0] <= a <= l[1] for a in ones) >= SINGLE_MIN]
    return [(a, r) for a, r in found if r != "load1" or any(lo <= a <= hi for lo, hi in crowded)]


def executable(m, o, index):
    """The image at o as an x86 executable with its debug relocations applied, which llvm-symbolizer can read. All
    kernels start at address 0, so section i moves to i * KERNEL_SPAN; index: {kernel section: i}."""
    shoff, = struct.unpack_from("<Q", m, o + 0x28)
    size, n, _ = struct.unpack_from("<HHH", m, o + 0x3a)
    sec = [struct.unpack_from("<IIQQQQIIQQ", m, o + shoff + i * size) for i in range(n)]
    img = bytearray(m[o:o + max(shoff + n * size, max(s[4] + s[5] for s in sec if s[1] != SHT_NOBITS))])
    struct.pack_into("<HH", img, 16, ET_EXEC, EM_X86_64)
    for i, s in enumerate(sec):
        struct.pack_into("<Q", img, shoff + i * size + 16, i * KERNEL_SPAN)
        if s[1] == SHT_RELA:
            symbols, target = sec[s[6]], sec[s[7]]
            for r in range(s[4], s[4] + s[5], 24):
                at, info, addend = struct.unpack_from("<QQq", img, r)
                if info & 0xffffffff in (1, 2):  # R_ZE_SYM_ADDR, R_ZE_SYM_ADDR_32
                    # a kernel is known by the symbol's name, its section number is that of the debug section
                    entry = symbols[4] + (info >> 32) * 24
                    name, value = struct.unpack_from("<I", img, entry)[0], struct.unpack_from("<Q", img, entry + 8)[0]
                    name = sec[symbols[6]][4] + name
                    value += index.get(bytes(img[name:img.index(0, name)]).decode(), 0) * KERNEL_SPAN
                    struct.pack_into("<Q" if info & 0xffffffff == 1 else "<I", img, target[4] + at, value + addend)
            struct.pack_into("<I", img, shoff + i * size + 4, 0)
    return img


def scan(path, offsets, source, symbolizer):
    """({(file, line, rule): {column: a kernel}}, kernels, {(rule, kernel): operations without a source line})"""
    out, kernels, lost = collections.defaultdict(dict), 0, collections.Counter()
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m, tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(offsets), 64):
            ask = []
            for no, o in enumerate(offsets[start:start + 64]):
                headers = list(sections(m, o))
                sec = {name: (a, l) for name, a, l in headers}
                index = {name: i for i, (name, _, _) in enumerate(headers) if name.startswith(".text.")}
                if ".ze_info" not in sec:
                    continue
                a, l = sec[".ze_info"]
                ks = [k for k in re.split(r"\n  - name: +", m[a:a + l].decode())[1:]
                      if "grf_count:" in k and ".text." + k.split("\n", 1)[0].strip() in sec]
                kernels += len(ks)
                obj = os.path.join(tmp, str(no))
                for k in ks:
                    name = k.split("\n", 1)[0].strip()
                    ta, tl = sec[".text." + name]
                    ops = scan_text(m[ta:ta + tl])
                    for rule in "spill", "private":
                        if re.search(r"\b%s_size: +[1-9]" % rule, k):
                            ops.append((0, rule))
                    ask += [(obj, index[".text." + name] * KERNEL_SPAN + addr, rule, name) for addr, rule in ops]
                if ask and ask[-1][0] == obj:
                    with open(obj, "wb") as g:
                        g.write(executable(m, o, index))
            if not ask:
                continue
            text = subprocess.run([symbolizer, "--inlines", "--output-style=JSON"], capture_output=True, text=True,
                                  input="".join(f'"{obj}" {addr:#x}\n' for obj, addr, _, _ in ask)).stdout
            for (_, addr, rule, name), line in zip(ask, text.splitlines(), strict=True):
                frames = [(os.path.realpath(s["FileName"]), s["Line"], s["Column"]) for s in json.loads(line).get("Symbol", [])]
                at = next((f for f in frames if f[1] and f[0].startswith(source + os.sep)), None)
                if at:
                    out[at[0], at[1], rule].setdefault(at[2], name)
                else:
                    lost[rule, name] += 1
    return dict(out), kernels, lost


def body_end(lines, start):
    """the last line of the function or struct whose declaration starts at index start, or None"""
    parens = braces = 0
    for no in range(start, len(lines)):
        code = re.sub(r'"(\\.|[^"\\])*"|\'(\\.|[^\'\\])\'|//.*', "", lines[no])
        for c in code:
            parens += (c in "([") - (c in ")]")
            if parens == 0 or braces:
                braces += (c == "{") - (c == "}")
                if c == "}" and braces == 0:
                    return no + 1
                if c == ";" and braces == 0:  # a declaration without a body
                    return None
    return None


def annotations(source):
    """({(file, line, rule): [count, line of the comment]}, [(file, line of the comment, last line, rule, first line)])"""
    allow, scopes = {}, []
    for path in sorted(glob.glob(os.path.join(source, "**", "*.[ch]pp"), recursive=True)):
        above, lines = [], open(path, encoding="utf-8").read().split("\n")
        for no, line in enumerate(lines, 1):
            if "// kernel-lint" in line:
                mark = re.search(r"// kernel-lint(-scope|-file)?: (\w+)(?: x(\d+))?  # \S", line)
                if not mark or mark[2] not in RULES or mark[1] and mark[3]:
                    sys.exit(f"{path}:{no}: expected // kernel-lint: <rule>[ x<count>]  # <reason> or "
                             f"// kernel-lint-(scope|file): <rule>  # <reason>, rules: {', '.join(RULES)}")
                if mark[1] == "-file":
                    scopes.append((path, no, len(lines), mark[2], 1))
                else:
                    above.append((mark[1], mark[2], int(mark[3] or 1), no))
            if line.strip() and not line.lstrip().startswith("//"):
                for scope, rule, count, at in above:
                    if scope:
                        end = body_end(lines, no - 1)
                        if end is None:
                            sys.exit(f"{path}:{at}: no function or struct body follows")
                        scopes.append((path, at, end, rule, at))
                    elif (path, no, rule) in allow:
                        sys.exit(f"{path}:{at}: a second {rule} annotation for line {no}, use x<count>")
                    else:
                        allow[path, no, rule] = [count, at]
                above = []
    return allow, scopes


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


def definition(source, name):
    """(file, line) of the function or struct that launches a kernel, or None"""
    rx = re.compile(r"^(?!.*;\s*$)(?:\S.*\W)?%s\s*[({:]|^\s*struct %s\b" % (re.escape(name), re.escape(name)))
    for path in sorted(glob.glob(os.path.join(source, "**", "*.[ch]pp"), recursive=True)):
        for no, line in enumerate(open(path, encoding="utf-8"), 1):
            if name in line and rx.search(line):
                return path, no
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library")
    ap.add_argument("--source", required=True, help="directory with the annotated sources")
    ap.add_argument("--all", action="store_true", help="print accepted operations too")
    ap.add_argument("--csv", help="write every operation, accepted or not")
    ap.add_argument("--symbolizer", default=shutil.which("llvm-symbolizer"))
    ap.add_argument("-j", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    if not args.symbolizer:
        sys.exit("llvm-symbolizer not found, use --symbolizer")
    source = os.path.realpath(args.source)
    allow, scopes = annotations(source)

    with open(args.library, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        offs = list(images(m))
    if not offs:
        sys.exit("no GPU code found: build with GGML_SYCL_DEVICE_ARCH set")
    found, kernels, lost = collections.defaultdict(dict), 0, collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(args.j) as ex:
        jobs = [ex.submit(scan, args.library, offs[i::args.j], source, args.symbolizer) for i in range(args.j)]
        for job in jobs:
            part, n, l = job.result()
            kernels += n
            lost += l
            for key, columns in part.items():
                found[key] |= columns

    # the compiler emits no line for some operations, and no line table at all for some ESIMD kernels
    unknown, places = collections.Counter(), {}
    names = subprocess.run(["c++filt"], input="\n".join(k for _, k in lost), text=True, capture_output=True).stdout.split("\n")
    for ((rule, kernel), n), name in zip(lost.items(), names):
        fam = family(name.removeprefix("typeinfo name for ")).split("/")[0].split("::")[-1]
        if fam not in places:
            places[fam] = definition(source, fam)
        if places[fam]:
            path, no = places[fam]
            end = body_end(open(path, encoding="utf-8").read().split("\n"), no - 1) or no
            if not any(p == path and r == rule and no <= l <= end for p, l, r in found):
                found[path, no, rule].setdefault(0, kernel)
        else:
            unknown[rule, fam] += n
    rows, used = [], set()
    for (path, line, rule), columns in sorted(found.items()):
        accepted = allow.get((path, line, rule), [0, 0])[0]
        for i, (p, _, last, r, first) in enumerate(scopes):
            if p == path and r == rule and first <= line <= last and not accepted:
                accepted = len(columns)
                used.add(i)
        rows.append((os.path.relpath(path, source), line, rule, len(columns), accepted, next(iter(columns.values()))))
    names = subprocess.run(["c++filt"], input="\n".join(r[5] for r in rows), text=True, capture_output=True).stdout.split("\n")
    rows = [r[:5] + (n.removeprefix("typeinfo name for "),) for r, n in zip(rows, names)]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("file", "line", "rule", "operations", "accepted", "kernel"))
            w.writerows(rows)
    bad = 0
    for path, line, rule, count, accepted, name in rows:
        bad += count > accepted
        if count > accepted or args.all:
            print(f"{path}:{line}: {rule}" + (f" x{count}" if count > 1 else "") +
                  (f", {accepted} accepted" if accepted else "") + f" in {family(name)}")
    for (path, line, rule), (count, at) in allow.items():
        n = len(found.get((path, line, rule), ()))
        if n < count:
            bad += 1
            print(f"{os.path.relpath(path, source)}:{at}: unused kernel-lint annotation: {rule} x{count}, found {n}")
    for i, (path, at, _, rule, first) in enumerate(scopes):
        if i not in used:
            bad += 1
            print(f"{os.path.relpath(path, source)}:{at}: unused kernel-lint-{"scope" if first == at else "file"} annotation: {rule}")
    for (rule, fam), n in unknown.items():
        print(f"no source line: {n} {rule} in {fam}")
    print(f"{kernels} kernels, {len(rows)} slow operations by line, {bad} findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
