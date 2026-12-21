"""Run from the checkout with python -m pytest protocol/tests."""
import json
from pathlib import Path
import subprocess
import sys

from protocol import md_protocol as codec

GOLDEN = Path(__file__).with_name("golden_sample.md")
SAMPLE = GOLDEN.parents[2] / "inference/examples/sample_outputs/vedderb_bldc_top.json"


def test_golden():
    text = GOLDEN.read_text(encoding="utf8")
    doc = codec.parse_markdown(text)
    assert doc == json.loads(SAMPLE.read_bytes())
    assert codec.render_markdown(doc) == text
    assert [len(doc[k]) for k in ("components", "terminals", "nets", "review_flags")] == [11, 74, 63, 37]


def test_escaping_and_projections():
    codec._self_test()


def test_standalone_without_site_packages():
    code = """
import runpy, sys
def guard(event, args):
    if event == 'import' and args[0].split('.')[0] == 'torch':
        raise AssertionError('unexpected torch import')
sys.addaudithook(guard)
d = runpy.run_path(sys.argv[1])
with open(sys.argv[2], encoding='utf8') as f:
    text = f.read()
assert d['render_markdown'](d['parse_markdown'](text)) == text
assert 'torch' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code,
                    codec.__file__, str(GOLDEN)], check=True)

