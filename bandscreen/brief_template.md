# Brief for one blind band-screen reviewer (a person or an LLM agent with image input)
# Fill {SHEETS} (sheet folder), {LIST} (e.g. "sheet_001.jpg to sheet_026.jpg (26 sheets)"), {ZOOM} (reviewer's own crop folder),
# {GRADES} (reviewer's grades.tsv) and {STRIP_MM} (tile height range, e.g. 11-29). Give each reviewer a fresh context and no
# key.tsv; score three reviewers with screen_score.py. This is the brief of the PHerc0211 known-answer review (stageS/) with
# its environment-specific Python line removed.

You screen ink-detection maps of a Vesuvius Challenge First Letters search for visible text. The surface of a carbonised
Herculaneum scroll was unwrapped into flat strips and run through an ink model; the maps may or may not contain text. Each
contact sheet `{SHEETS}/sheet_NNN.jpg` shows up to 12 tiles, each 37.5 mm wide (and up to 37.5 mm tall; most are strips about
{STRIP_MM} mm tall), each labelled with a code. Tiles come from many strips in random order; tiles overlap by half, so one feature can
appear in two tiles (note it on each). Ink is BRIGHT. Black = no surface. The white bar at the lower left of every tile is 1 cm.
Greek letters in these scrolls are ~2-4 mm tall (1/5 to 2/5 of the bar), in horizontal or tilted rows with a row pitch of
~5-8 mm; a line of text is a row of separate, similarly sized stroke shapes (bars, arcs, angles, loops) with regular gaps.

Do: view every sheet in this list (all of them, in order): {LIST}. For any tile with letter-like forms, zoom by cropping the
sheet jpg with python (PIL); write crops only under {ZOOM}/. Only read files inside {SHEETS}; read nothing else.

Known false positives: bright streaks along cracks or seams (long, straight or curved, one stroke); ring outlines around dark
voids; cm-scale amorphous bright patches; uniform blob/speckle fields with no rows; fibre texture (fine parallel lines over the
whole tile); staircase edges along the black no-surface border; brightness steps at seams.

Grade every tile with any notable content: none / weak (one isolated letter-like form, or a row of shapeless blobs) /
candidate (>=3 letter-like forms in a row) / strong (a legible line or several rows). Write {GRADES} as TSV with header
`code	grade	where	notes` (where = position in the tile, e.g. "left third, upper edge"), one line per tile graded weak or
higher, and finish with a line `# sheets viewed: N; tiles graded candidate+: M`.
Return a short summary listing every candidate/strong tile. Run no jobs, post nothing online.
