""" A .tshb density carried inside the CIF it was refined with.

add() appends the records as CIF loops after the last line of a CIF, leaving
the bytes before it alone; extract() writes the .tshb back, byte for byte, so
a deposited CIF holds everything a rerun needs to reproduce its form factors.

The items follow rho_CIF's layout (one loop per term type, linked by an atom
id) but not its model: rho_CIF has Hansen-Coppens multipoles in local axes,
l <= 4 and one Slater radial per l, a .tshb has any number of Gaussian shells
per l in the Cartesian frame plus spherical terms. So the items carry their own
prefix, PREFIX; renaming is that one constant.

  _<P>_format_version        .tshb version, so extract() writes the same one
  _<P>_header                the .tshb header verbatim (FRAME, UNITS, SOURCE,
                             ED, COVERAGE, PARTS, provenance lines)
  _<P>_source_file/_sha256   the .tshb it came from; extract() checks the sha
  loop _<P>_atom_            id label part Z scatterer_id (32 hex or '.')
  loop _<P>_shell_           atom_id shell_id l m alpha coeff, one row per m:
                             c_lm r^l exp(-alpha r^2) Y_lm(r/|r|), e/A^3
  loop _<P>_spherical_       atom_id type (gaussian c exp(-a r^2) |
                             slater c r^n exp(-zeta r)) coeff n exponent
  loop _<P>_fterm_           atom_id a b, form factor terms a exp(-b s)

The frame is cctbx's orthogonalisation of the CIF's cell (a along x, b in the
xy plane), Angstrom; Y_lm are orthonormal real harmonics (harmonic_expansion.h)
and the density is at full occupancy. Floats are written with repr(), which
reads back to the same double.

  libtbx.python -m smtbx.structure_factors.direct.tshb_cif add in.cif in.tshb [out.cif]
  libtbx.python -m smtbx.structure_factors.direct.tshb_cif extract in.cif out.tshb
"""
from __future__ import absolute_import, division, print_function

import binascii, hashlib, math, os, struct, sys
from collections import OrderedDict

import cctbx.array_family.flex  # noqa: the direct ext needs cctbx's converters first
from smtbx.structure_factors.direct import tshb

PREFIX = "_olex2_rho"
FRAME = "cctbx orthogonalisation of the cell: a along x, b in the xy plane"
HARMONICS = ("orthonormal real Y_lm, m = -l..l; sqrt2 (-1)^m Re/Im of the "
             "Condon-Shortley Y_l^|m|")


def _num(x):
  x = float(x)
  assert math.isfinite(x), x       # CIF has no inf/nan
  return repr(x)


def _word(s):
  """ A label as one CIF value; labels never need more than plain quotes. """
  assert s and "\n" not in s, repr(s)
  if any(c.isspace() for c in s) or s[0] in "_#$'\"[];" or s in ".?":
    assert "' " not in s and not s.endswith("'"), repr(s)
    return "'%s'" % s
  return s


def _raw(file_name):
  """ (version, header bytes, file bytes) """
  data = open(file_name, "rb").read()
  assert data[:4] == b"TSHB", "%s is not a .tshb" % file_name
  version, n = struct.unpack_from("<II", data, 4)
  return version, data[12:12 + n], data


def cif_text(tshb_file):
  """ The loops for one .tshb, as CIF text ending in a newline. """
  version, header, data = _raw(tshb_file)
  _, atoms = tshb.read(tshb_file)
  text = header.decode("utf-8")
  assert not any(l.startswith(";") for l in text.split("\n")), \
    "a header line starts with ';' and would end the text field"
  out = ["", "# %s: %s (%d records)" % (PREFIX, os.path.basename(tshb_file), len(atoms)),
         "%s_format_version %d" % (PREFIX, version),
         "%s_source_file %s" % (PREFIX, _word(os.path.basename(tshb_file))),
         "%s_source_sha256 %s" % (PREFIX, hashlib.sha256(data).hexdigest()),
         "%s_frame '%s'" % (PREFIX, FRAME),
         "%s_harmonics '%s'" % (PREFIX, HARMONICS),
         "%s_header" % PREFIX, ";", text, ";"]

  def loop(cat, cols, rows):
    if rows:                      # CIF has no empty loops
      out.extend(["", "loop_"] + ["%s_%s_%s" % (PREFIX, cat, c) for c in cols])
      out.extend(" ".join(r) for r in rows)

  loop("atom", ("id", "label", "part", "Z", "scatterer_id"),
       [(str(i), _word(a.label), str(a.part), str(a.z),
         "." if a.key is None else binascii.hexlify(bytes(a.key)).decode())
        for i, a in enumerate(atoms, 1)])
  loop("shell", ("atom_id", "shell_id", "l", "m", "alpha", "coeff"),
       [(str(i), str(j), str(s.l), str(m - s.l), _num(s.alpha), _num(c))
        for i, a in enumerate(atoms, 1) for j, s in enumerate(a.shells, 1)
        for m, c in enumerate(s.c)])
  loop("spherical", ("atom_id", "type", "coeff", "n", "exponent"),
       [(str(i), "gaussian", _num(c), ".", _num(e)) for i, a in enumerate(atoms, 1)
        for c, e in a.gaussians] +
       [(str(i), "slater", _num(c), _num(n), _num(z)) for i, a in enumerate(atoms, 1)
        for c, n, z in a.slaters])
  loop("fterm", ("atom_id", "a", "b"),
       [(str(i), _num(a_), _num(b)) for i, a in enumerate(atoms, 1)
        for a_, b in a.exponentials])
  return "\n".join(out) + "\n"


def _block(cif_file):
  """ The last data block holding PREFIX items, else the last block. """
  import iotbx.cif
  model = iotbx.cif.reader(file_path=cif_file).model()
  blocks = list(model.values())
  assert blocks, "%s has no data block" % cif_file
  held = [b for b in blocks if "%s_format_version" % PREFIX in b]
  return (held or blocks)[-1]


def match(cif_file, labels):
  """ (matched, unmatched, spare): .tshb labels found / not found among the
  block's _atom_site_label, and site labels without a record. Case-blind, as
  the readers match labels. """
  block = _block(cif_file)
  sites = [str(s) for s in block.get("_atom_site_label", [])]
  have = set(s.upper() for s in sites)
  want = set(l.upper() for l in labels)
  return ([l for l in labels if l.upper() in have],
          [l for l in labels if l.upper() not in have],
          [s for s in sites if s.upper() not in want])


def add(cif_file, tshb_file, out_file=None):
  """ Append tshb_file's loops to cif_file (in place if out_file is None);
  returns match()'s report. A CIF that already holds PREFIX items is refused
  rather than given a second set. """
  src = open(cif_file, "rb").read()
  if ("%s_format_version" % PREFIX).encode() in src:
    raise ValueError("%s already holds %s items" % (cif_file, PREFIX))
  text = cif_text(tshb_file).encode("utf-8")
  if not src.endswith(b"\n"):
    text = b"\n" + text
  with open(out_file or cif_file, "wb") as f:
    f.write(src + text)
  _, atoms = tshb.read(tshb_file)
  return match(out_file or cif_file, [a.label for a in atoms])


def records(cif_file):
  """ (version, header bytes, sha256 or None, [tshb.atom]) from a CIF. """
  b = _block(cif_file)
  p = PREFIX
  if "%s_format_version" % p not in b:
    raise ValueError("%s holds no %s items" % (cif_file, p))
  version = int(b["%s_format_version" % p])
  # CIF line ends are \n, \r\n or \r; Olex2 rewrites a refined CIF with \r\n,
  # which the reader leaves inside the text field. A .tshb header uses \n.
  header = str(b["%s_header" % p]).replace("\r\n", "\n").replace("\r", "\n")
  if header.startswith("\n"):     # the line breaks after ';' and before the
    header = header[1:]           # closing ';' are syntax, not header
  if header.endswith("\n"):
    header = header[:-1]
  col = lambda cat, c: list(b.get("%s_%s_%s" % (p, cat, c), []))
  ids = [int(i) for i in col("atom", "id")]
  assert ids == list(range(1, len(ids) + 1)), "atom ids must run 1..n"
  shells = OrderedDict((i, OrderedDict()) for i in ids)
  for i, j, l, m, alpha, c in zip(*[col("shell", c) for c in
                                    ("atom_id", "shell_id", "l", "m", "alpha", "coeff")]):
    s = shells[int(i)].setdefault(int(j), [int(l), float(alpha), []])
    assert s[0] == int(l) and s[1] == float(alpha), (i, j)
    assert int(m) == len(s[2]) - s[0], ("shell rows out of m order", i, j, m)
    s[2].append(float(c))
  extras = dict((i, ([], [], [])) for i in ids)
  for i, t, c, n, e in zip(*[col("spherical", c) for c in
                             ("atom_id", "type", "coeff", "n", "exponent")]):
    if t == "gaussian":
      extras[int(i)][0].append((float(c), float(e)))
    else:
      assert t == "slater", t
      extras[int(i)][1].append((float(c), float(n), float(e)))
  for i, a_, b_ in zip(*[col("fterm", c) for c in ("atom_id", "a", "b")]):
    extras[int(i)][2].append((float(a_), float(b_)))
  atoms = []
  for i, label, part, z, key in zip(ids, *[col("atom", c) for c in
                                           ("label", "part", "Z", "scatterer_id")]):
    sh = [tshb.shell(l, alpha, c) for l, alpha, c in shells[i].values()]
    for s in sh:
      assert len(s.c) == 2*s.l + 1, (label, s.l, len(s.c))
    atoms.append(tshb.atom(str(label), sh, *extras[i], z=int(z),
                           key=None if key == "." else binascii.unhexlify(key),
                           part=int(part)))
  sha = b.get("%s_source_sha256" % p)
  return version, header.encode("utf-8"), sha and str(sha), atoms


def extract(cif_file, out_file):
  """ Write the .tshb back. True if it is byte-identical to the source file
  (its sha256), False if no sha was stored; raises if the sha differs. """
  version, header, sha, atoms = records(cif_file)
  tshb.write(out_file, atoms, min_version=version, text=header)
  got = hashlib.sha256(open(out_file, "rb").read()).hexdigest()
  if sha is None:
    return False
  if got != sha:
    raise ValueError("%s: rewritten .tshb sha256 %s differs from the stored %s"
                     % (out_file, got, sha))
  return True


def run(args):
  if len(args) in (3, 4) and args[0] == "add":
    matched, unmatched, spare = add(*args[1:])
    print("%d records matched to _atom_site_label, %d unmatched %s, %d sites "
          "without a record %s" % (len(matched), len(unmatched), unmatched[:10],
                                   len(spare), spare[:10]))
  elif len(args) == 3 and args[0] == "extract":
    same = extract(args[1], args[2])
    print("%s written, %s" % (args[2], "byte-identical to the source (sha256)"
                              if same else "no source sha256 stored to check"))
  else:
    print(__doc__.split("\n\n")[-1])
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(run(sys.argv[1:]))
