# CircuitRead exports

Run the local CLI with trusted model weights. For example,

~~~sh
circuitread board.png --checkpoint CircuitRead-1.4-Mix --geom-checkpoint weights/v14_instance_unet_best.pt --geom-routes all --batch 12 --svg --bom --spice --out results
~~~

The default Markdown, JSON, connectivity netlist and offline viewer remain available. Use `--no-html` to skip the viewer. The optional formats appear next to the input stem in the output directory. The manifest in `summary.json` lists each generated file.

## Placement BOM

`--bom` adds a UTF-8 CSV with a row for each component. Quantity is one per placement or zero for DNP. Review status, flags and pin count help identify uncertain records. Unobserved footprint, manufacturer and part number fields remain empty. Verify part identities before procurement. Spreadsheet formula prefixes in visible fields are escaped with an apostrophe.

The last two fields carry numbered chunks of the original JSON for a lossless round-trip. Import columns through Flags for a purchasing view. Retain all fields for read-back. A graph with no components or unusually large metadata may have zero-quantity rows with status `metadata`. Sorting complete rows preserves the record.

## SPICE connectivity

`--spice` writes an ASCII `.cir` deck. Recognized two-terminal R, C and L placements use primitive syntax when their values parse. For example, 4k7 becomes 4.7k, uppercase M becomes MEG, and lowercase m remains milli. Bare values are interpreted in base units. The exporter uses node 0 for an explicit 0 net, otherwise for GND if present. Other names are mapped to unique identifiers, with original names in comments. Contacts without a net receive distinct open nodes.

Nonprimitive devices and unparsed values use X instances and empty subcircuit declarations. Contacts follow natural pin order, recorded in comments. DNP and pinless records remain in the graph record. Replace empty declarations with verified models and check their port order, power rails, units and missing contacts before running any simulation. No stimulus or analysis is invented.

## Reading the original graph

The exporters use the Python standard library. The import helpers reconstruct the original prediction from graph records in comments or CSV fields. Changes to visible circuit lines or purchasing cells are independent of that record. Keep the original JSON for editing. Both formats contain the full prediction, including source metadata, so treat exports as confidential when appropriate.

~~~python
from circuitread_universal.exporters import to_bom, from_bom, to_spice, from_spice

assert from_bom(to_bom(doc)) == doc
assert from_spice(to_spice(doc)) == doc
~~~

Semantic SVG preserves component values and terminal-to-net membership. The graph record and SVG checks validate serialization only. Review the inferred circuit against the source image.
