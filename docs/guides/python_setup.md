# Set up CARWatch and Jupyter with uv

This guide creates a small, isolated Python environment for a CARWatch analysis.
It works on macOS, Linux, and Windows and does not require a pre-existing Python
installation.

## What uv manages

[`uv`](https://docs.astral.sh/uv/) installs a suitable Python version and keeps
each analysis project separate from the rest of the computer. The project
contains:

- `pyproject.toml`, which lists the packages required by the analysis;
- `uv.lock`, which records the exact package versions;
- `.venv`, the isolated Python environment created by `uv`.

Do not edit `.venv` manually. Use `uv add`, `uv remove`, and `uv sync` to manage
the environment.

## 1. Open a terminal

- **macOS:** Open the **Terminal** application.
- **Linux:** Open the terminal application provided by the distribution.
- **Windows:** Open **PowerShell**.

Commands in this guide are entered into that terminal, not into a Python or
Jupyter cell.

## 2. Install uv

### macOS and Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows

Run this command in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal after installation. Confirm that `uv` is
available:

```bash
uv --version
```

Alternative installation methods are listed in the
[official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

## 3. Create an analysis project

Choose a location for the analysis, then run:

```bash
mkdir carwatch-analysis
cd carwatch-analysis
uv init --python 3.11
```

The last command initializes the project and tells `uv` to use Python 3.11.
The same commands work in macOS Terminal, a Linux terminal, and Windows
PowerShell.

## 4. Install CARWatch and Jupyter

Install CARWatch from PyPI:

```bash
uv add carwatch
```

Add JupyterLab and its Python kernel to the analysis environment:

```bash
uv add jupyterlab ipykernel
```

`uv` now creates `.venv`, installs Python if necessary, installs all packages,
and writes the exact resolved versions to `uv.lock`. Register a named kernel so
the project environment remains identifiable when opening notebooks:

```bash
uv run python -m ipykernel install --user \
  --name carwatch-analysis \
  --display-name "Python (carwatch-analysis)"
```

Select **Python (carwatch-analysis)** as the notebook kernel. This connects the
notebook to this project's `.venv`, including its CARWatch installation.

To use the latest unreleased source instead of the PyPI release, run:

```bash
uv add "carwatch @ git+https://github.com/carwatch-tools/carwatch-python.git"
```

## 5. Start JupyterLab

Copy existing `.ipynb` files into the `carwatch-analysis` folder, or create a
new notebook after starting JupyterLab:

```bash
uv run jupyter lab
```

JupyterLab opens in the web browser. Select **Python (carwatch-analysis)** and
verify that it can import CARWatch:

```python
import carwatch as cw

print(cw.__version__)
```

Keep the terminal window open while JupyterLab is running. To stop JupyterLab,
return to the terminal and press `Ctrl+C`.

## 6. Continue the analysis later

Open a terminal, return to the project folder, restore the recorded
environment, and start JupyterLab:

```bash
cd carwatch-analysis
uv sync
uv run jupyter lab
```

No manual environment activation is needed. Prefixing a command with `uv run`
ensures that it uses the correct project environment.

## Reproducible collaboration

Share the notebooks, `pyproject.toml`, and `uv.lock` with collaborators. Do not
share or commit `.venv`; another researcher can recreate it by running:

```bash
uv sync
```

Add further analysis packages through `uv`, for example:

```bash
uv add matplotlib seaborn
```

This records the dependencies instead of installing them invisibly from a
notebook cell.

## Further reading

- [MaD Lab Python setup tips](https://github.com/mad-lab-fau/mad-cookiecutter/blob/main/python-setup-tips.md)
- [Using uv with Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/)
- [Working on projects with uv](https://docs.astral.sh/uv/guides/projects/)
