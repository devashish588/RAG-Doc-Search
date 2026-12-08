# Phase Two implementation boundaries

Decision: code-change. The canonical PDF extractor dropped native vector
fraction bars and gated OCR on whole-page character count. Downstream answer
substitutions cannot restore reliable source evidence. Repairs live in
`backend/pdf_layout.py` (native geometry) and `backend/pdf_extraction.py`
(extraction orchestration and evidence storage).

Existing native text, public page numbering, source filtering and metadata
contracts are preserved. Table rows remain together when they fit the configured
chunk size; long rows repeat table/row identity and keep their full cell evidence
in metadata. New evidence routes resolve files through registered document
summaries, not arbitrary client paths. Text generation, visual reasoning,
confidence and ranking behavior remain the responsibility of later phases.

Validation posture: diagnostic reproductions and regression tests, followed by
fresh corpus ingestion and the frozen development evaluation. There is no
claim of exhaustive coverage of every possible PDF encoding/layout.

Persistence: assets and manifests use schema/extraction version 2 under
`DATA_DIR/pdf_assets/v2/<original PDF SHA-256>/`. Old indexes stay readable;
older uploads must be reindexed to receive the new extraction and asset API.
No migration deletes or rewrites existing user data. Phase Two is evaluated
using a separate storage directory. OCR results are cached by rendered-image
SHA-256 and retain pixel boxes/scores; extraction always rebuilds source
coordinates and duplicate filtering from the current page layout.

Known boundaries: ruled-table detection and first-row header assumptions are
explicit, not universal table understanding. Missing geometry differs from a
blank exercise cell; recognized merged slots link to their anchor. Complex
private-font bracket components and unreadable glyphs remain recorded for
visual review. Fraction reconstruction is restricted to confirmed table-cell
interiors. Unstructured page/figure math retains native layout and images with
potential-layout review flags; its rules are never guessed to be division.
Inside cells, reconstruction requires native horizontal bars,
centred contiguous operands and short mathematical tokens. Prose header rules,
graph axes and unaligned labels are explicitly covered by negative regressions.
Raised fraction operands are left intact for visual review instead of losing
their exponents during reconstruction.
The extractor does not solve exercises. Image OCR
may misread labels; low-confidence lines stay in evidence instead of becoming
searchable facts. Vector clusters are geometrical candidates, not semantic
figure segmentation. All pages retain renders for later vision processing.

Both public upload routes use the existing V2 ingestion queue. The historical
direct-ingestion helpers remain for compatibility, outside that active HTTP
path; new PDF geometry has one canonical owner, PageLayout. The prior
`_text_with_superscripts` helper delegates to it rather than maintaining a
second implementation.

Changes remain in the working tree. No commit was created because task paths
overlap pre-existing uncommitted changes; staging whole files would include
unrelated earlier work. The final source snapshot and result seal identify the
verified bytes without modifying Git history.
