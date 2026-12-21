# circuitread-md-v1

The codec uses Python's standard library. The installed namespace is `circuitread_protocol`. In a checkout, run `python -m pytest protocol/tests` after installing `.[test]`.

The header records the schema, source, image size, checkpoint, weight digest and mode. Components carry a reference, value, category, status, center and flags. Terminals bind a reference and pin to a location, role, net and evidence. Nets list endpoints and scope. Review flags identify uncertain targets and explain why they need attention. Coordinates refer to the source image.

```python
import json
from pathlib import Path
from circuitread_protocol.md_protocol import parse_markdown, render_markdown

text = Path("protocol/tests/golden_sample.md").read_text(encoding="utf8")
doc = parse_markdown(text)
payload = json.dumps(doc, ensure_ascii=False)
assert render_markdown(json.loads(payload)) == text
```

Lossless round trips apply to canonical Markdown emitted by this version. The renderer formats coordinates to at most two decimal places and escapes cell separators. Preserve the original JSON for full precision and auxiliary fields. Arbitrary Markdown formatting and unknown keys are outside this guarantee. `doc_to_electrical_rows` and `doc_to_physical_draft` project the parsed report into scoring inputs.

