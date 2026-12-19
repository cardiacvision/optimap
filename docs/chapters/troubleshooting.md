# Troubleshooting
Issues can arise while running `optimap` locally as a result of missing imports or other specifics related to system configuration. This page maintains documentation and solutions for such issues.

### ImportError with jupyter notebooks
This issue relates to the notebooks found in `docs/tutorials`. The error message below occurs when first trying to run cells with `install optimap` and other basic setup. It may also appear as a `TqdmWarning`.

```
ImportError: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
```
This can be resolved by running (in the working environment):
```python
pip install ipywidgets
jupyter nbextension enable --py widgetsnbextension
```

### FigureCanvasAgg is non-interactive (e.g. for loading canvas with compute_cv)
The error message may look something like this:
```
UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown
```
And the matplotlib interface will not display. `PySide6` is the library used by `optimap` to support the interactive canvas, but based on the system in use, `PyQt6` may be necessary instead; in this case, run (in the working environment):
```python
pip install PyQt6        
```   

If you encounter additional bugs, please feel free to report them at the [issue page](https://github.com/cardiacvision/optimap/issues).          
