""" A .tshb carried in a CIF (tshb_cif) comes back byte for byte. """
from __future__ import absolute_import, division, print_function

import os, random, tempfile
import cctbx.array_family.flex  # noqa: before the smtbx ext
from smtbx.structure_factors.direct import tshb, tshb_cif

CIF = """data_test
_cell_length_a 10.0
_cell_length_b 11.0
_cell_length_c 12.0
_cell_angle_alpha 90
_cell_angle_beta 100
_cell_angle_gamma 90
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 0.1 0.2 0.3
O1 0.4 0.5 0.6
N9 0.7 0.8 0.9"""          # no final newline, on purpose


def records(rng, v4):
  out = []
  for i, label in enumerate(("C1", "o1", "H1A")):
    shells = [tshb.shell(l, rng.uniform(0.1, 50), [rng.uniform(-1, 1)*10**rng.randint(-12, 3)
                                                   for _ in range(2*l + 1)])
              for l in (0, 0, 1, 2, 3, 4, 2)]
    if not v4:
      out.append(tshb.atom(label, shells))
      continue
    out.append(tshb.atom(label, shells,
      gaussians=[(rng.uniform(-5, 5), rng.uniform(0.1, 9)) for _ in range(i)],
      slaters=[(rng.uniform(-5, 5), rng.choice((0.0, 2.0, 1.5, -1.25)), rng.uniform(1, 9))
               for _ in range(2 - i)],
      exponentials=[(-0.0, 1/3.)] * i, z=(6, 8, 1)[i],
      key=bytes(bytearray(rng.randrange(256) for _ in range(16))) if i != 1 else None,
      part=(0, 1, -2)[i]))
  return out


def exercise(v4):
  rng = random.Random(7)
  d = tempfile.mkdtemp()
  src, cif, back = (os.path.join(d, n) for n in ("in.tshb", "in.cif", "back.tshb"))
  header = {"SOURCE": "NoSpherA2", "ED": "true", "COVERAGE": "partial",
            "NOTE": "x: y 'z' ; #1"} if v4 else None
  tshb.write(src, records(rng, v4), header=header, min_version=4 if v4 else 1)
  open(cif, "w").write(CIF)
  matched, unmatched, spare = tshb_cif.add(cif, src)
  assert matched == ["C1", "o1"] and unmatched == ["H1A"] and spare == ["N9"], \
    (matched, unmatched, spare)
  assert open(cif).read().startswith(CIF + "\n")       # original bytes kept
  assert tshb_cif.extract(cif, back) is True
  assert open(back, "rb").read() == open(src, "rb").read()
  # Olex2 rewrites the refined CIF with \r\n line ends; the header survives
  crlf = os.path.join(d, "crlf.cif")
  open(crlf, "wb").write(open(cif, "rb").read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
  assert tshb_cif.extract(crlf, back) is True
  try:
    tshb_cif.add(cif, src)
  except ValueError:
    pass
  else:
    raise AssertionError("a second set was appended")
  # a shell row out of m order is caught, not silently reordered
  text = open(cif).read()
  first = [l for l in text.split("\n") if l.startswith("1 1 0 0 ")][0]
  open(cif, "w").write(text.replace(first, first.replace("1 1 0 0 ", "1 1 0 1 ", 1)))
  try:
    tshb_cif.extract(cif, back)
  except AssertionError:
    pass
  else:
    raise AssertionError("a bad m was accepted")
  print("\tversion %d .tshb through a CIF: byte-identical, %d -> %d bytes"
        % (4 if v4 else 1, os.path.getsize(src), len(text) - len(CIF)))


def run():
  exercise(v4=False)
  exercise(v4=True)
  print("OK")


if __name__ == "__main__":
  run()
