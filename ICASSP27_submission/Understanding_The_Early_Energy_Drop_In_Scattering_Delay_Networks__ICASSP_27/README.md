# ICASSP version — what's here and what you still need to do

`main.tex` is the compressed conference version of the journal draft. It compiles
clean locally (`latexmk -pdf main.tex`): **4 pages of content + 1 page of
references, 0 overfull boxes**.

## Before you submit

1. **Replace `figs/edc_aes_room.pdf`.** It is currently a placeholder box. Copy
   the real file from Overleaf. **Keep its aspect ratio at or below 4:3 (w:h)
   including the legend** — the journal version of this figure is roughly square
   because of its 12-entry legend, and at that height the paper spills to 5
   pages. Drop HO-SDN `K=2` or thin the `c` sweep to 3 curves if needed.
2. **Copy your current `references.bib` from Overleaf.** The local copy is stale:
   `Abel2006ASR`, `ISO3382_1_2009`, `cox_1993`, `mezza2025dsdn` are cited here but
   missing from it. (The journal `main.tex` additionally cites `scipy` and
   `bradley_2003`, also missing locally — **check those on Overleaf before the
   journal deadline.**)
3. **Swap the template.** The preamble is marked `TEMPLATE SWAP`; instructions
   for moving to `spconf.sty` are in the header comment. Text density is close
   enough that the page count carries over within ~0.1 page — but recheck.
4. **Add the author affiliation** (currently names only).

## What was cut vs. the journal, per your supervisor's list

Left out, as instructed: the `w`/`v` microphone-weighting equivalence derivation,
the fast superposition optimisation, the diagonal-source predictor experiment,
the Monte-Carlo random rooms and absorption sweep, and the extraction-optimum
coefficients. The `H_src` rule is referred to only as ongoing work, without
naming the descriptor.

## What was put back, as you asked

- **Table I** — `c_n`, `|p⁻_dom|`, `|p⁻_non|`, `SR⁻`, `Γ(c)` over `c ∈ {−3…7}`.
  All values re-derived and checked against the formulas in the text.
- **Fig. 3** — node/mic pressure evolution along dominant vs non-dominant paths,
  framed so it *earns* its place: at `c=1` both paths land on exactly `1/5` at
  the second order, which is the empirical confirmation of Eq. (5).
- The `1 < c < 11/3` observation (dominant direction not actually favoured) is
  folded into that subsection in two lines instead of a separate appendix.

## The one float I dropped

The **spatial EDC-RMSE maps** did not fit. The block is preserved, commented out,
right before Fig. 4 in `main.tex`. Its message (error large for central sources,
near-zero near corners, correction acts where the error is) is carried
numerically by Table II's per-source columns and by the text in Sec. III-B.

**If you would rather have the maps than the node-pressure figure**, uncomment
that block and delete Fig. 3 plus its Sec. IV-A text — the two cost about the
same space.

## Page-budget levers, in the order I would spend them

1. Drop the `c_wall-glob` rows from Table II (−2 lines, costs the
   "0.50 dB" data point).
2. Drop the clarity/`C50` sentence and its footnote (−4 lines).
3. Drop Fig. 3 + Sec. IV-A (−0.75 column, the big one).
