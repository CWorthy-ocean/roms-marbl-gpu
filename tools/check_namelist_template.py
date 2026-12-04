#!/usr/bin/env python3
"""Check the GPU namelist vocabulary against a ucla-roms checkout.

usage: python3 tools/check_namelist_template.py <ucla-roms checkout>

Three checks, all against <ucla-roms checkout>:

1. src/namelist.nml (the GPU template) equals ucla-roms's src/namelist.nml above the
   line that starts with "!!!! roms-marbl-gpu: GPU-ONLY SECTION" (the template is
   ucla-roms's, byte for byte, followed by a GPU-only section).
2. The retired_t(...) entries and the known_groups list of src/host/namelist_scan.F90
   equal those of ucla-roms's src/namelist_scan_mod.F90. The GPU-only retired entries sit
   at the end of the table, after the comment line "GPU-ONLY RETIRED ENTRIES", and are
   ignored.
3. Each group read in src/host/cpu_only_groups.F90 has exactly the key list of the same
   group in ucla-roms's src/namelist.nml (names compared without regard to case).

Exit status 0 when all three agree; otherwise the differences are printed and the status
is 1 (2 for a missing file or marker). Standard library only. Run it after every change to
ucla-roms's template or scan tables, or to the GPU copies.
"""
import argparse
import difflib
import os
import re
import sys

MARKER = "!!!! roms-marbl-gpu: GPU-ONLY SECTION"
GPU_RETIRED_MARK = "GPU-ONLY RETIRED ENTRIES"


def die(msg):
    print("check_namelist_template.py: %s" % msg, file=sys.stderr)
    sys.exit(2)


def read(path):
    try:
        with open(path, newline="") as f:
            return f.read()
    except OSError as e:
        die(str(e))


def strip_fortran_comments(text):
    """Remove '!' comments outside quotes, keep line structure."""
    out = []
    for line in text.split("\n"):
        q = None
        for i, c in enumerate(line):
            if q:
                if c == q:
                    q = None
            elif c in "'\"":
                q = c
            elif c == "!":
                line = line[:i]
                break
        out.append(line)
    return "\n".join(out)


def join_continuations(text):
    return re.sub(r"&[ \t]*\n[ \t]*&?", " ", text)


def scan_tables(path, cut_gpu_only):
    """(retired entries, known_groups) of a namelist scan source."""
    raw = read(path)
    if cut_gpu_only:
        k = raw.find(GPU_RETIRED_MARK)
        if k < 0:
            die("no '%s' comment in %s" % (GPU_RETIRED_MARK, path))
        # keep the table's closing "& ]" out of the way: cut the retired entries there, the
        # known_groups list is read from the full text
        retired_raw = raw[:k]
    else:
        retired_raw = raw
    start = raw.find("retired(*)")
    if start < 0:
        die("no retired(*) table in %s" % path)
    retired_text = join_continuations(strip_fortran_comments(retired_raw[start:]))
    end = retired_text.find("]")
    if end >= 0 and not cut_gpu_only:
        retired_text = retired_text[:end]
    entries = re.findall(r"retired_t\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*(?:,\s*(\.true\.|\.false\.))?\s*\)",
                         retired_text)
    entries = [(g, k, n, d == ".true.") for g, k, n, d in entries]
    kg = join_continuations(strip_fortran_comments(raw))
    m = re.search(r"known_groups\(\*\)\s*=\s*\[character\(len=name_len\)\s*::(.*?)\]", kg, re.S)
    if not m:
        die("no known_groups list in %s" % path)
    groups = re.findall(r"'([^']*)'", m.group(1))
    return entries, groups


def template_groups(text):
    """{GROUP: [keys]} of a namelist template (keys lower case, '!' comments removed)."""
    groups, cur = {}, None
    for line in strip_fortran_comments(text).split("\n"):
        s = line.strip()
        m = re.match(r"&(\w+)", s)
        if m and cur is None:
            cur = m.group(1).upper()
            groups[cur] = []
            continue
        if cur is None:
            continue
        if s == "/" or s.lower() in ("&end", "$end"):
            cur = None
            continue
        for k in re.findall(r"(?:^|[\s,])([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s*=", s):
            if k.lower() not in groups[cur]:
                groups[cur].append(k.lower())
    return groups


def gpu_cpu_only_groups(path):
    """{GROUP: [keys]} of the namelist statements in cpu_only_groups.F90."""
    text = join_continuations(strip_fortran_comments(read(path)))
    groups = {}
    for name, keys in re.findall(r"namelist\s*/\s*(\w+)\s*/\s*([^\n]*)", text, re.I):
        groups[name.upper()] = [k.strip().lower() for k in keys.split(",") if k.strip()]
    return groups


def diff_lists(title, a, b, na, nb):
    ok = a == b
    if not ok:
        print("DIFFERENT: %s" % title)
        sa = ["%r" % (x,) for x in a]
        sb = ["%r" % (x,) for x in b]
        sys.stdout.writelines(l + "\n" for l in difflib.unified_diff(sa, sb, fromfile=na, tofile=nb, lineterm=""))
    return ok


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ucla_roms", help="path of a ucla-roms checkout")
    ap.add_argument("--template", default=os.path.join(here, "..", "src", "namelist.nml"),
                    help="the GPU template (default: src/namelist.nml of this repository)")
    ap.add_argument("--scan", default=os.path.join(here, "..", "src", "host", "namelist_scan.F90"),
                    help="the GPU scan tables (default: src/host/namelist_scan.F90)")
    ap.add_argument("--cpu-only", default=os.path.join(here, "..", "src", "host", "cpu_only_groups.F90"),
                    help="the GPU readers of CPU-only groups (default: src/host/cpu_only_groups.F90)")
    args = ap.parse_args()
    status = 0

    # 1. the template
    cpu_path = os.path.join(args.ucla_roms, "src", "namelist.nml")
    cpu = read(cpu_path)
    gpu = read(args.template)
    if gpu.startswith(MARKER):
        pos = -1
    else:
        pos = gpu.find("\n" + MARKER)
        if pos < 0:
            die("no line starting with '%s' in %s" % (MARKER, args.template))
    head = "" if pos < 0 else gpu[:pos + 1]
    if head == cpu:
        print("OK: %s above the marker equals %s" % (args.template, cpu_path))
    else:
        sys.stdout.writelines(difflib.unified_diff(cpu.splitlines(keepends=True), head.splitlines(keepends=True),
                                                   fromfile=cpu_path, tofile=args.template + " (above the marker)"))
        print("\nDIFFERENT: refresh the template above the marker from %s" % cpu_path)
        status = 1

    # 2. the scan tables
    cpu_scan = os.path.join(args.ucla_roms, "src", "namelist_scan_mod.F90")
    cr, cg = scan_tables(cpu_scan, False)
    gr, gg = scan_tables(args.scan, True)
    ok_r = diff_lists("retired_t entries (above the GPU-only block)", cr, gr, cpu_scan, args.scan)
    ok_g = diff_lists("known_groups", cg, gg, cpu_scan, args.scan)
    if ok_r and ok_g:
        print("OK: %d retired entries and %d known groups of %s equal those of %s" %
              (len(cr), len(cg), args.scan, cpu_scan))
    else:
        status = 1

    # 3. the CPU-only groups
    tg = template_groups(cpu)
    og = gpu_cpu_only_groups(args.cpu_only)
    bad = False
    for g, keys in sorted(og.items()):
        if g not in tg:
            print("DIFFERENT: group %s of %s is not in %s" % (g, args.cpu_only, cpu_path))
            bad = True
            continue
        if sorted(set(keys)) != sorted(set(tg[g])) or len(keys) != len(set(keys)):
            print("DIFFERENT: group %s: keys only in the GPU reader: %s; only in the template: %s" %
                  (g, sorted(set(keys) - set(tg[g])) or "none", sorted(set(tg[g]) - set(keys)) or "none"))
            bad = True
    if bad:
        status = 1
    else:
        print("OK: the %d groups of %s have the key lists of %s" % (len(og), args.cpu_only, cpu_path))
    return status


if __name__ == "__main__":
    sys.exit(main())
