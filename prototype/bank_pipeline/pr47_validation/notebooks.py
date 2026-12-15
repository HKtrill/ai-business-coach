"""Execute only the two output-free evidence sections, each with a new kernel."""
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from upstream_regeneration.records import BANK_ROOT, file_sha256_lf

SOURCE = BANK_ROOT / "feature_research/training_research.ipynb"
SHA = "631aef29bbb67e5ba631c8f0255462a8f74ad4864293c3307bc7eea39c58725f"
SETUP = """import os, sys
from pathlib import Path
from IPython.display import Image, display
from io import BytesIO
from pr47_validation.guard import no_fits
guard = no_fits()
guard.__enter__()
print(sys.executable)
"""
HISTORY = """from feature_research.pr46_figures import CHECKPOINT
os.environ['PR46_CHECKPOINT_RUN'] = CHECKPOINT['run']
def show(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    display(Image(data=buf.getvalue()))
"""


def section(pr):
    if file_sha256_lf(SOURCE) != SHA:
        raise ValueError("Training Research source changed")
    src = nbformat.read(SOURCE, as_version=4)
    cells = [c for c in src.cells if c.id.startswith(pr + "-")]
    if len(cells) != {"pr46": 10, "pr47": 6}[pr] or any(c.get("outputs") or c.get("execution_count") for c in cells):
        raise ValueError(pr + " evidence cells")
    setup = nbformat.v4.new_code_cell(SETUP + (HISTORY if pr == "pr46" else ""))
    return nbformat.v4.new_notebook(cells=[setup, *cells], metadata={"source_lf_sha256": SHA, "section": pr})


def execute(folder, pr):
    nb = section(pr)
    client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                            resources={"metadata": {"path": str(BANK_ROOT)}})
    client.execute()
    code = [c for c in nb.cells if c.cell_type == "code"]
    if any(not c.outputs or c.execution_count != i for i, c in enumerate(code, 1)):
        raise ValueError(pr + " incomplete replay")
    if Path(code[0].outputs[-1].text.strip().splitlines()[-1]).resolve() != Path(sys.executable).resolve():
        raise ValueError("python3 kernel differs from the validation interpreter")
    images = sum("image/png" in o.get("data", {}) for c in code for o in c.outputs)
    if images != {"pr46": 6, "pr47": 7}[pr]:
        raise ValueError(f"{pr} rendered {images} figures")
    nbformat.validate(nb)
    path = folder / (pr + "_training_research_replay.ipynb")
    with path.open("x", encoding="utf8") as stream:
        nbformat.write(nb, stream)
    print(json.dumps(dict(section=pr, cells=len(code) - 1, images=images, source=SHA, file=path.name)))


if __name__ == "__main__":
    for name in ("pr46", "pr47"):
        execute(Path(sys.argv[1]), name)
