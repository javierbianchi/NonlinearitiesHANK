# Code for "How Small is Small? Non-linearities in Heterogeneous Agent Models"

Replication code for "[How Small is Small? Non-linearities in Heterogeneous Agent Models](https://javierbianchi.com/research_working/Bianchi_Kaplan_2026.pdf)," by Javier Bianchi and Greg Kaplan. It reproduces all the paper's figures and tables.

## Organization

- `code/run_paper.py` runs the whole pipeline; the other scripts in `code/` are its steps.
- `replicate.ipynb` runs the same pipeline from Jupyter, layer by layer, and shows each figure as it is produced.
- `matlab/`: income-process discretization and figures.
- `inputs/`: supplied inputs. `current_paper_figure_map.csv` gives the layer that makes each figure file.
- `figures/`: the 62 figure PDFs, named by figure number (`fig01a.pdf` is Figure 1(a)). `figures_only.tex` typesets them with the tables.
- `output/appendix_tables/`: Tables A.1–A.4 and C.1–C.3.
- `logs_run_paper/`: one log per stage. The other folders the run creates hold intermediate results.

## Requirements

- Python 3.14 and `python -m pip install -r requirements.txt`.
- MATLAB R2024b with the Statistics and Machine Learning Toolbox. If it is neither on the `PATH` nor in its default folder, set `MATLAB_EXE` to its executable.
- Optional: LaTeX (`latexmk`) for `figures_only.tex`; Jupyter for the notebook.

`python code/run_paper.py --check` checks the setup in a few seconds, without solving any model.

## Running

| Command | Time | Runs |
|---|---|---|
| `python code/run_paper.py --layer baseline` | 23 min | Quick start: layer 1 |
| `python code/run_paper.py --part main` | 2 h 40 min | Main figures: layers 1–8 |
| `python code/run_paper.py --part appendix` | 3 h | Remaining figures and tables: layer 9, after `--part main` |
| `python code/run_paper.py` | 5 h 40 min | Everything |

Other options: `--layer <name>` runs one layer, `--list` shows the layers and stages, `--dry-run` prints the commands, `--from <stage>` resumes, and `--stages <names>` runs only those stages.

After layer 1, `python code/check_results.py` compares the baseline's key numbers (C1–C3, L/N in PE and GE at 1%, 5% and 10%) with reference values, in seconds.

Times: 8 parallel workers on a MacBook Pro (Apple M3 Max, 14 cores, 36 GB, macOS 26.7).

## Figure map

| Layer | Time | Needs | Main figures | Appendix |
|---|---|---|---|---|
| 1 `baseline` | 23 min | | 1, 2(a), 3, 5(a) | E.2–E.4, G.6 |
| 2 `fixed_share` | 1 min | 1 | 6 | |
| 3 `flex_prices` | 8 min | 1 | 5(b) | |
| 4 `targeting_share` | 8 min | 1 | 8(a) | |
| 5 `fourth_order` | 27 min | 1 | 4 | |
| 6 `scenarios` | 16 min | 1 | 2(b) | E.1, E.5 |
| 7 `other_shocks` | 24 min | 1 | 8(b) | H.1(a–d) |
| 8 `closures` | 53 min | 1, 6 | 7 | G.5, G.7 |
| 9 `appendix` | 3 h | 1–8 | | C.1, C.2, C.3, E.6, G.1–G.4, H.1(e); Tables A.1–A.4, C.1–C.3 |

A layer whose inputs are missing stops and names the layer to run first. Figure F.1 is drawn in TikZ in `figures_only.tex`.

## Notes

To redraw the figures from existing results, call `callfigs` from `matlab/`.

To typeset the paper's figures and tables after running the whole pipeline:

```bash
latexmk -pdf figures_only.tex
```
