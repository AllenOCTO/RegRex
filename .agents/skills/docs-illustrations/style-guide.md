# Docs illustration style guide

Detail for the `docs-illustrations` skill. Paths are relative to this file.

## Display asset provenance

Guide, Compare, and Tune retain the supplied original transparent PNGs. The two
`*-display.png` additions are unmodified, reduced, palette-quantized copies from
[commit `7dd1b3bb`](https://github.com/AllenOCTO/RegRex/commit/7dd1b3bbb5adac1c667a37e411ccb0e8e9b91735)
in #603: `regrex/plotting/assets/rex_held_out.png` (340 × 320) and
`regrex/plotting/assets/rex_edit.png` (332 × 320). Their original drawings were not
available in this checkout. These copies are display assets, not editable source
artwork; preserve any originals under `docs/assets/` if they become available.
Only the two PNGs are reused from #603. Review and Samples are not used; the
existing logo already supplies the guitar pose.

## Matching the logo’s green

Pages use `*-matched.png` display derivatives; keep the original files above.
The canonical logo remains unchanged. Each pose’s main-green anchor is mapped
exactly to the logo’s `#4B8028`, with proportional channel scaling retaining the
shading. This changes only green pixels, preserving dimensions, transparency,
near-black outlines, coats, and other colored details.

| Source asset | Main-green anchor |
| --- | --- |
| [rex-guide.png](../../../docs/assets/rex-guide.png) | `#529B2A` |
| [rex-compare.png](../../../docs/assets/rex-compare.png) | `#54A232` |
| [rex-tune.png](../../../docs/assets/rex-tune.png) | `#5B9430` |
| [rex-held-out-display.png](../../../docs/assets/rex-held-out-display.png) | `#438524` |
| [rex-edit-display.png](../../../docs/assets/rex-edit-display.png) | `#54A32E` |

To reproduce the remap, start from the retained source, never from a matched
copy. Select pixels with alpha greater than zero, `G >= 64`, `100G >= 115R`, and
`100G >= 135B`; retain every other pixel unchanged. The anchor is the most common
selected RGB value among pixels with alpha at least 240. Scale each selected
channel by its target/anchor ratio, round to the nearest integer (half up), and clamp to
0–255. Keep the alpha channel unchanged and save losslessly without resizing or
palette quantization. Verify that dimensions, every alpha value, and all
unselected pixels match the source exactly before replacing a display derivative.

## Recurring comic universe

Use a playful, welcoming, hand-drawn scientific comic: warm paper, thick and
slightly imperfect near-black contours, thinner internal details, rounded chunky
forms, flat fills, modest shading, and subtle paper texture. Avoid sleek vector
art, 3D, photorealism, glossy gradients, neon colors, pure white backgrounds,
pixel-art conversion, and clutter. One panel explains one technical idea; humor
and physical metaphors must clarify actual behavior.

| Character | Identity and role |
| --- | --- |
| Professor Rex | The logo's green T. rex: broad friendly face, black sunglasses, cream lab coat, short arms, sturdy body, and long tail. Explains and guides. The DNA guitar is an optional identity cue and must not obscure the science. |
| Gym Rex | The same Rex without a coat, celebrating a demonstrated successful outcome; never implies an unverified performance gain. |
| Nervous Rex | The same Rex, worried or puzzled by a question or problem; keep sympathetic. |
| Bug | Small, round, expressive purple software bug, visually distinct from data, chromosome, or parameter characters. |

Science objects may have simple faces when useful, but keep accurate labels and
do not anthropomorphize everything. Favor concise speech bubbles, arrows,
clipboards, yellow placards, wrenches, shields, and small sparkles only when they
explain the topic. Short comic labels may use uppercase hand lettering;
scientific terms need readable type and identifiers such as `train_chroms` need
monospace. Avoid paragraphs, tiny code, unrelated science icons, meme templates,
and random cast redesigns.

## Documentation story: from DNA patterns to testable designs

The audience is biologists who use Python but are new to regulatory sequence
models. Keep a connected DNA strip, cell-type symbols, Rex, and consistent drawing
language across six self-contained panels in this fixed order:

| Panel | Visual action | Scientific meaning |
| --- | --- | --- |
| 1. Ask | A scientist brings sequences and cell-type measurements; curious Rex holds the DNA guitar. | “What makes this sequence active here?” Introduce the question, not an answer. |
| 2. Predict | DNA enters a selected model; named cell-type activity tracks emerge. | Outputs are predictions, depend on the selected model and cell type, and are not measured data. |
| 3. Learn | Rex pairs sequences with measured activities; held-out examples stay behind a separate boundary. | No held-out data enters fitting or selection unless the workflow explicitly permits it. Never depict test measurements feeding training. |
| 4. Interpret | Original and edited sequences differ at a clearly marked position and lead to comparable predictions. | Change only the specified bases. A change in prediction or attribution is not experimental proof or a causal claim. |
| 5. Compare | Two named models face the same held-out dataset, with matching plot axes, units, and scales. | Compare a common evaluation setup; identify metrics in editable text or clear labels. |
| 6. Design and test | Candidate sequences show predicted target and off-target activity beside a baseline, then move toward a separate experimental bench. | Keep target and off-target quantities separate and scales consistent. Predicted specificity motivates testing; the experimental outcome remains unknown. No “validated enhancer” stamp. |

Distinguish measurements from predictions with markers, line styles, and a legend;
keep cell type and track identity explicit. Never encode meaning only by color.
If numerical parity matters, show exact matching values or a verification meter,
not a vague impression of closeness. Do not invent implementation details,
performance claims, or scientific results.

## Artwork delivery and acceptance

- Deliver **six separate source illustrations**, with consistent aspect ratio,
  framing, visual weight, and safe margins. A contact sheet is for review only.
- Desktop may use two columns or illustrations beside explanatory text. Mobile
  stacks one per row in order 1–6, without cropping the key action. Test readability
  at the smallest intended mobile size; move tiny plot labels into page text.
- Keep captions, headings, scientific terms, track names, and precise claims as
  editable HTML outside the artwork. Place verified API examples alongside panels;
  never bake code into an image.
- Provide concise alt text per panel and a complete plain-text transcript of the
  action and scientific meaning. The page must make sense without the images.
- Render actual scientific plots deterministically from verified data, then place
  them alongside or within illustrations. Image generation must not invent exact
  values, axes, or curves.
- Before acceptance, check Rex's identity, warm palette, hand-inked contours,
  one readable idea per panel, split boundaries, data flow, prediction/measurement
  distinctions, fair comparisons, and absence of unearned validation claims.

Other formats share this language: a **single-panel PR cartoon** uses 16:9, one
central metaphor, optional BEFORE/AFTER, a few short labels, and one or two Rex
characters. A **TL;DR infographic** uses 16:9 and two to four conceptual zones with
Professor Rex guiding. Use character-free diagrams only when explicitly requested
for a cleaner comic variant.

Resolve visual references in order: supplied logo or character sheet, this style
guide, current technical task, then finished cartoons as inspiration only.
Accuracy and readability govern every metaphor.
