import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Rectangle
import numpy as np

from ..utils import _print, interactive_backend
from ._core import extract_traces, show_traces
from ._point_clicker import PointClicker
from ..image import show_image


@interactive_backend
def select_positions(image, title="Click to select positions", num_points=None, as_integers=True, **kwargs):
    """Interactive selection of positions on an image.
    Click on the image to select a position. Right click to remove a position. Close the window to finish.

    If ``num_points`` is specified, the window will close automatically once that many points have been selected.

    Parameters
    ----------
    image : 2D array
        Image to select positions from
    title : str, optional
        Title for the figure, by default "Click to select positions"
    num_points : int, optional
        Number of points to select before automatically closing, by default None
    as_integers : bool, optional
        Return pixel coordinates if True, by default True
    kwargs : dict, optional
        Additional keyword arguments for :py:func:`optimap.show_image`

    Returns
    -------
    list of tuples
        List of selected positions
    """

    if image.ndim == 3:
        image = image[0]

    fig, ax = plt.subplots()
    show_image(image, ax=ax, **kwargs)
    ax.set_title(title)
    klicker = PointClicker(ax, as_integer=as_integers)
    
    if num_points:
        # Add callback to close the figure when the desired number of points is reached
        def check_points(pos):
            if len(klicker.get_positions()) >= num_points:
                plt.close(fig)
                
        klicker.on_point_added(check_points)
    
    plt.show(block=True)

    return klicker.get_positions()

@interactive_backend
def select_position_pairs(image, title="Click to select pairs of positions", as_integers=True, **kwargs):
    """Interactive selection of positions on an image.
    Click on the image to select a position. Right click to remove a position. Close the window to finish.

    If ``num_points`` is specified, the window will close automatically once that many points have been selected.

    Parameters
    ----------
    image : 2D array
        Image to select positions from
    title : str, optional
        Title for the figure, by default "Click to select positions"
    as_integers : bool, optional
        Return pixel coordinates if True, by default True
    kwargs : dict, optional
        Additional keyword arguments for :py:func:`optimap.show_image`

    Returns
    -------
    list of tuples
        List of selected positions
    """

    if image.ndim == 3:
        image = image[0]

    fig, ax = plt.subplots()
    show_image(image, ax=ax, **kwargs)
    ax.set_title(title)
    klicker = PointClicker(ax, as_integer=as_integers)

    dialog_lbwh = (0.35, 0.20, 0.30, 0.80)
    border_lbwh = (0.35, 0.10, 0.5, 0.5)
    close_button_lbwh = (1.538, 0.588, 0.12, 0.06)
    done_button_lbwh = (0.82, 0.02, 0.15, 0.05)

    ## Dialog involved with data validtion (even number of points)

    dialog_ax = fig.add_axes(dialog_lbwh,
                             zorder=20)
    dialog_ax.set_axis_off() #hide axis components
    dialog_ax.patch.set_visible(True)
    dialog_ax.patch.set_facecolor("white")
    dialog_ax.patch.set_edgecolor("black")
    dialog_ax.set_visible(False)
    dialog_ax.text(
        0.5,
        0.62,
        "Please select an even number of points to form pairs.",
        transform=dialog_ax.transAxes,
        ha="center",
        va="top",
        wrap=True,
        zorder=22,
        bbox={"facecolor": "white", "edgecolor": "black", "alpha": 1.0, "pad": 8}
    )

    dialog_ax.add_patch(Rectangle((100, 100), 2, 6,
             edgecolor = 'pink',
             facecolor = 'blue',
             fill=True,
             lw=5))

    close_ax = dialog_ax.inset_axes(close_button_lbwh, zorder=23)
    close_ax.set_visible(False)
    close_button = Button(close_ax, "×")

    def hide_dialog(event):
        dialog_ax.set_visible(False)
        close_ax.set_visible(False)
        fig.canvas.draw_idle()

    close_button.on_clicked(hide_dialog)


    ## Handle completion of point selection

    done_ax = fig.add_axes(done_button_lbwh)
    done_button = Button(done_ax, "Done")

    def finish_selection(event):
        if len(klicker.get_positions()) % 2 == 0:
            plt.close(fig)
        else:
            dialog_ax.set_visible(True)
            close_ax.set_visible(True)
            fig.canvas.draw_idle()

    done_button.on_clicked(finish_selection)
    
    plt.show(block=True)

    return klicker.get_positions()

@interactive_backend
def select_traces(video, size=5, ref_frame=0, x=None, fps=None):
    """Interactive selection/plotting of traces from a video. Click on the image to select a position.
    Right click to remove a position. Close the window to finish.

    Parameters
    ----------
    video : 3D np.ndarray
        Video to select traces from
    size : int
        Size parameter for trace
    ref_frame : int or np.ndarray
        Reference frame of the first video to show. If an integer, the frame is taken from the video. If an array, the array is used.
    x : 1D array, optional
        X-axis values, by default None. See :py:func:`show_traces` for details.
    fps : float, optional
        Frames per second, by default None. See :py:func:`show_traces` for details.

    Returns
    -------
    traces : 2D np.ndarray
        Traces of the selected positions
    positions : list of tuples
        List of selected positions
    """
    _print(
        "Click positions on the image, close the window to finish. Right click a point to remove it."
    )
    if isinstance(ref_frame, np.ndarray):
        image = ref_frame
    else:
        image = video[ref_frame]

    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(14, 7))

    # subplot 0: image
    axs[0].imshow(image, cmap="gray", interpolation="none")
    axs[0].set_title("Click to select positions")
    klicker = PointClicker(axs[0], as_integer=True)

    # subplot 1: traces
    def setup_trace_axis():
        axs[1].set_xlim(0, video.shape[0])
        axs[1].set_xlabel("Frame")
        axs[1].set_ylabel("Intensity")
    setup_trace_axis()

    def update():
        nonlocal axs, fig
        axs[1].clear()
        traces = extract_traces(video, klicker.get_positions(), size)
        show_traces(traces, ax=axs[1], x=x, fps=fps)
        fig.canvas.draw()

    klicker.on_point_added(lambda pos: update())
    klicker.on_point_removed(lambda pos, idx: update())
    plt.show(block=True)

    coords = klicker.get_positions()
    traces = extract_traces(video, coords, size)
    return traces, coords
