# Third-party notices

The bulk of this repository is original work under the BSD 3-Clause license in
`LICENSE`. Two baselines we compare against are third-party, and two files here
are derived from them. Both upstream licenses require their copyright notice to
be retained in redistributions of source, so they are reproduced below.

The baseline sources themselves are **not** redistributed here —
`extern/setup_scripts/` clones them from upstream, and `extern/CELL/` and
`extern/SKSG/` are gitignored.

---

## CELL — "NetGAN without GAN: From Random Walks to Low-Rank Approximations"

Heidrich et al. Upstream: https://github.com/hheidrich/CELL

`extern/driver_scripts/cell_wrapper.py` contains a derived work:
`graph_from_scores_fast` is a deliberately bit-identical reimplementation of
CELL's `cell.utils.graph_from_scores`, reusing its arithmetic and RNG call
sequence verbatim so that a timing comparison measures CELL's method rather
than a scipy sparse-assembly artefact. Several lines are copied exactly. The
wrapper also monkey-patches the upstream function at import time.

```
MIT License

Copyright (c) 2020 Holger Heidrich

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## SKSG — "Generative Graph Models based on Laplacian Spectra"

Shine & Kempe. Upstream:
https://github.com/alanadakotashine/spectral_generation

`extern/setup_scripts/sksg_fixes.patch` is a unified diff against that
repository's `fiedRoundEigScore.c` and `spectralGen.m`, and therefore embeds
upstream source lines as context and as modified lines. `extern/SKSG_README.md`
documents what each hunk fixes and why the code does not build as distributed.

The files in `extern/sksg_support/` are **our own** and are covered by
`LICENSE`, not by the notice below — `heap.{c,h}` supplies a min-heap upstream
refers to but never published, `cplexlp.m` is a shim written against the
documented `cplexlp`/`linprog` signatures, and `build_mex.m` and `sksg_run.m`
are original drivers.

```
Copyright (c) 2014, Elias
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## Graph data

No graph data is redistributed here; `py/download_*.py` fetch each exemplar
from its original source. Those datasets carry their own terms — see the
provenance table in `README.md` and each script's docstring.
