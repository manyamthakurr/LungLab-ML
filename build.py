# Refresh the model parameters in the self-contained web page.
import json
from pathlib import Path
root = Path(__file__).resolve().parent
page = root / 'index.html'
prefix, rest = page.read_bytes().split(b'),M=', 1)
old, suffix = rest.split(b',Y=', 1)
models = json.loads(old)
new = json.loads((root / 'frozen.json').read_text())
assert set(new) == {'stack', 'plane'}
for name, model in new.items():
    assert len(model['w']) == 64 and len(model['mu']) == len(model['sd']) == 63
    assert model['cut'] == 0.28, 'Review the cutoff documentation before changing the published model.'
models.update(new)
page.write_bytes(prefix + b'),M=' + json.dumps(models,allow_nan=False).encode() + b',Y=' + suffix)
