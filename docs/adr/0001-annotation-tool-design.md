# 0001: Antibiogram Annotation Tool — Core Design

## Status

Accepted

## Context

The goal is a desktop annotation tool for antibiogram images (petri dish
plates showing antibiotic disks and their inhibition halos), used to build
two independent training datasets:

1. A **classifier** trained on cropped antibiotic-disk images, labeled by
   antibiotic acronym.
2. A **segmentation model** trained on inhibition-halo boundaries, labeled
   with a single class (`halo`).

The tool must let the user browse a folder of thousands of images one at a
time, draw/adjust annotations per region, reuse label sets across images
with identical disk layouts, and persist work incrementally without losing
progress on a crash. Annotating well is the immediate goal; training the
downstream models is a separate, later concern.

## Decision

**Annotation storage**: one JSON file per image, containing a flat list of
region annotations. Each region has an id, a geometry (`circle`,
`ellipse`, or `polygon` — extensible to support future non-antibiogram
use), a `role` (`disk` or `halo`), and a `label` (an antibiotic acronym for
disks, or the fixed string `halo` for halos). There is no relational link
between a halo and its "owning" disk — the two label vocabularies are
independent because they feed two unrelated training pipelines. Raster
(PNG) masks are not the source of truth; they can be derived from the JSON
at export time for whichever downstream model needs a dense mask.

**Pre-annotation algorithm**: threshold the image, run
`cv2.findContours`, then `cv2.fitEllipse` on the resulting contours —
applied uniformly to both disks and halos. This replaces the originally
proposed `HoughCircles`-only approach because halos are frequently
elliptical or irregular (adjacent halos merging, edge effects, irregular
growth), and a circle-only fit would bake that approximation error into
segmentation ground truth. A full manual "draw from scratch" tool is a
first-class fallback for any region the algorithm misses or gets wrong,
not just circle-nudging.

**Label sets**: a saved label set is an ordered list of labels. Regions on
a new image are ordered left-to-right, top-to-bottom (raster scan order),
and labels are applied positionally: `min(len(saved_set),
len(detected_regions))` labels get placed, with any excess in either list
ignored. No count-matching validation blocks application — mismatches are
expected to be fixed manually after the set is applied.

**Persistence model**: annotations autosave per-image, triggered on
navigation (moving left/right or jumping to another image) — not on a
batch-level "submit." The "load 20 images at a time" behavior is purely a
pagination/lazy-loading mechanism to avoid holding thousands of images in
memory at once; it has no bearing on when annotations are persisted.

**Mirroring**: dropped. Not part of the tool.

**Zoom/pan**: zoom and pan apply to the image viewport only, independent
of the UI widget/toolbar layer, so zooming never displaces annotation
controls.

**Done-when**: there is no fixed annotation-count milestone. The workflow
is iterative — annotate an arbitrary batch, train/evaluate the relevant
model (classifier or segmentation), and if accuracy is insufficient,
annotate more and repeat.

## Consequences

- Two independent label vocabularies (single-class `halo`,
  multi-class antibiotic acronyms) mean no cross-referencing UI or data
  structure is needed between disks and halos — simpler schema, but also
  means the tool cannot answer "which antibiotic caused this halo" without
  separately adding that relationship later, if a future use case needs it.
- Using `fitEllipse` uniformly (instead of a disk/halo-specific
  algorithm) trades some precision on disks (which are physically circular
  by manufacture) for one simpler, uniform pre-annotation pipeline. This
  was an explicit simplification to adjust later if needed.
- Positional (order-based) label-set application is a convenience, not a
  correctness guarantee — silently wrong assignments are possible when
  detected-region count or order doesn't match the saved set. Accepted
  because mismatches are visually obvious and cheap to fix manually.
- Per-image autosave means "batch of 20" carries no transactional
  meaning — crash recovery only ever loses in-progress work on the single
  image being annotated, not the rest of the batch.
- The vector-JSON-as-source-of-truth choice keeps the schema extensible
  (new geometry types can be added later, e.g. freeform polygons for other
  annotation projects) without a migration of past annotations, since PNG
  masks are always derived, never stored as the canonical record.

## Alternatives Considered

- **PNG masks as source of truth**: rejected. Multiple same-image
  instances with different labels require either multi-channel masks or
  an instance-ID image plus a label lookup table; overlapping/adjacent
  regions blur at boundaries; edits are harder than moving vector points.
- **`HoughCircles` for pre-annotation**: rejected as the sole algorithm.
  Circle-only fitting doesn't capture the ellipsoid/irregular shape of
  real inhibition halos, which matters because the halo output feeds a
  segmentation model where boundary precision is the point.
- **Explicit halo↔disk relationship** (e.g. click-to-link, or nearest-disk
  inference): rejected for this tool. Not needed by either downstream
  pipeline (classifier only needs disk crops + acronym; segmentation only
  needs halo boundary + single class).
- **Batch-level save (submit after each 20-image batch)**: rejected.
  Confirmed to risk losing up to 19 images of work on a crash; replaced
  with per-image autosave on navigation.
- **Strict count-matching validation when applying a saved label set**:
  rejected. Adds friction for a case the user considers low-risk, since
  mis-assigned labels are easy to spot and correct after the fact.
- **Mirroring/flip view**: proposed, then dropped by the user as
  unnecessary complexity with no clear use case.
