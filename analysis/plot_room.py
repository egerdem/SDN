import matplotlib
import platform
if platform.system() == 'Darwin':
    matplotlib.use('Qt5Agg')

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List
import pyroomacoustics as pra
import textwrap

from matplotlib.ticker import FormatStrFormatter
from .plotting_utils import DISPLAY_NAME_MAP, PLOT_CONFIG, get_display_name, get_color, get_linestyle, plot_reflection_vertical_lines

def plot_room(room, ax=None):
    """Plot room geometry with source, mic, and walls."""
    if ax is None:
        plt.close('all')  # Close any existing plots
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
    
    # Plot source and microphone
    ax.scatter(room.source.sx, room.source.sy, room.source.sz, 
              color='green', s=100, label='Source')
    ax.scatter(room.micPos.x, room.micPos.y, room.micPos.z, 
              color='red', s=100, label='Microphone')
    
    # Define colors for each wall
    wall_colors = {
        'floor': 'lightgray',
        'ceiling': 'darkgray',
        'west': 'lightblue',
        'east': 'lightgreen',
        'north': 'pink',
        'south': 'wheat'
    }
    
    # Plot walls using plane equations
    for wall_label, wall in room.walls.items():
        # Find the largest coefficient to determine which variable to solve for
        coeffs = [abs(wall.plane_coeffs.a), 
                 abs(wall.plane_coeffs.b), 
                 abs(wall.plane_coeffs.c)]
        max_coeff_idx = np.argmax(coeffs)
        
        # Create a grid of points based on the dominant coefficient
        if max_coeff_idx == 2:  # z is dominant
            xx, yy = np.meshgrid(np.linspace(0, room.x, 10),
                               np.linspace(0, room.y, 10))
            zz = (-wall.plane_coeffs.a * xx - wall.plane_coeffs.b * yy 
                  - wall.plane_coeffs.d) / wall.plane_coeffs.c
        
        elif max_coeff_idx == 0:  # x is dominant
            yy, zz = np.meshgrid(np.linspace(0, room.y, 10),
                               np.linspace(0, room.z, 10))
            xx = (-wall.plane_coeffs.b * yy - wall.plane_coeffs.c * zz 
                  - wall.plane_coeffs.d) / wall.plane_coeffs.a
            
        else:  # y is dominant
            xx, zz = np.meshgrid(np.linspace(0, room.x, 10),
                               np.linspace(0, room.z, 10))
            yy = (-wall.plane_coeffs.a * xx - wall.plane_coeffs.c * zz 
                  - wall.plane_coeffs.d) / wall.plane_coeffs.b
            
        surf = ax.plot_surface(xx, yy, zz, alpha=0.3,
                             color=wall_colors[wall_label])
        
        # Add wall label at the center of each wall, but offset from the surface
        center_x = xx.mean()
        center_y = yy.mean()
        center_z = zz.mean()
        
        # Calculate offset direction based on wall normal vector
        normal = np.array([wall.plane_coeffs.a, wall.plane_coeffs.b, wall.plane_coeffs.c])
        normal = normal / np.linalg.norm(normal)  # Normalize the vector
        offset = 0  # Adjust this value to control label distance from wall
        
        # Apply offset to center position
        label_x = center_x + normal[0] * offset
        label_y = center_y + normal[1] * offset
        label_z = center_z + normal[2] * offset
        
        ax.text(label_x, label_y, label_z, wall_label, 
                horizontalalignment='center', verticalalignment='center')
        
        # Plot node positions
        node_pos = wall.node_positions
        ax.scatter(node_pos.x, node_pos.y, node_pos.z, color='black', s=20)
    
    # Set labels
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Room Geometry')  # Simplified base title
    
    # Set axis limits
    ax.set_xlim([0, room.x])
    ax.set_ylim([0, room.y])
    ax.set_zlim([0, room.z])
    
    # Add legend
    ax.legend()
    
    # Make the plot interactive
    # plt.ion()  # Turn on interactive mode
    
    # Enable mouse rotation
    ax.mouse_init()
    
    return ax  # Return the axis for further plotting

def plot_ism_path(room, ism_calc, path: List[str], ax=None):
    """
    Visualize an ISM path with all image sources and reflection points.
    """
    if ax is None:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        plot_room(room, ax)
    
    # Get path without 'm' for dictionary lookups
    path_key = tuple(path[:-1])
    
    # Check if path exists in calculated paths
    if path_key not in ism_calc.node_positions:
        print(f"Warning: Path {' → '.join(path)} not found in calculated paths.")
        print(f"Make sure to calculate paths up to order {len(path)-2}")
        return ax
    
    # Set title to show the path
    path_str = ' → '.join(path)  # Using arrow instead of hyphen
    ax.set_title(f'ISM Path: {path_str}', pad=20)  # Added some padding
    
    # Calculate and collect all intermediate image sources
    image_sources = []
    for i in range(1, len(path)-1):  # -1 to exclude 'm'
        intermediate_path = path[:i+1]  # Include one more wall each time
        intermediate_key = tuple(intermediate_path)
        if intermediate_key not in ism_calc.image_sources:
            # Calculate if not already cached
            print("this print should never be necessary")
            image_source = ism_calc.calculate_image_source(intermediate_path)
        else:
            image_source = ism_calc.image_sources[intermediate_key]
        image_sources.append(image_source)
    
    # Get reflection points
    reflection_points = ism_calc.node_positions[path_key]
    
    # Plot image sources with different shades of purple
    purple_shades = plt.cm.Purples(np.linspace(0.5, 0.9, len(image_sources)))
    for i, source in enumerate(image_sources):
        ax.scatter(source.x, source.y, source.z,
                  color=purple_shades[i], s=100,
                  label=f'Image Source {i+1} ({path[i+1]} wall)')
    
    # Plot reflection points with colors matching their path segments
    reflection_colors = plt.cm.Reds(np.linspace(0.4, 0.8, len(reflection_points)))
    for i, point in enumerate(reflection_points):
        ax.scatter(point.x, point.y, point.z,
                  color=reflection_colors[i], s=100,
                  label=f'Reflection Point {i+1} ({path[i+1]} wall)')
    
    # Get the path object from shared tracker
    path_obj = next(p for p in ism_calc.path_tracker.paths['ISM'][len(path)-2] 
                   if p.nodes == path)
    
    # Draw path segments with decreasing intensity and show lengths
    points = [room.source.srcPos] + reflection_points + [room.micPos]
    segment_colors = plt.cm.Reds(np.linspace(0.3, 0.7, len(points)-1))
    linewidths = np.linspace(3, 1, len(points)-1)
    alphas = np.linspace(1.0, 0.6, len(points)-1)
    
    # Plot segments with length labels
    for i in range(len(points)-1):
        p1, p2 = points[i], points[i+1]
        
        # Draw the line segment
        ax.plot([p1.x, p2.x], [p1.y, p2.y], [p1.z, p2.z],
                '--',
                color=segment_colors[i],
                linewidth=linewidths[i],
                alpha=alphas[i],
                label=f'Path Segment {i+1}' if i==0 else None)
        
        # Calculate segment length
        segment_length = p1.getDistance(p2)
        
        # Calculate midpoint for label position
        mid_x = (p1.x + p2.x) / 2
        mid_y = (p1.y + p2.y) / 2
        mid_z = (p1.z + p2.z) / 2
        
        # Add length label with small offset
        offset = 0.1  # Adjust this value to change label position
        ax.text(mid_x + offset, mid_y + offset, mid_z + offset, 
                f'{segment_length:.2f}m',
                color=segment_colors[i],
                alpha=alphas[i])
    
    # Print path details using stored information
    print(f"\nPath: {' → '.join(path)}")
    print(f"Image source total distance: {path_obj.distance:.2f}m")
    print(f"Segment distances: {' + '.join(f'{d:.2f}' for d in path_obj.segment_distances)}m")
    print(f"Sum of segments distance: {path_obj.total_segment_distance:.2f}m")
    print(f"Difference: {abs(path_obj.distance - path_obj.total_segment_distance):.6f}m")
    if not path_obj.is_valid:
        print("(INVALID PATH)")
    
    plt.legend()
    return ax

def calculate_rt60_theoretical(room_dim, absorption):
    """Calculate theoretical RT60 using Sabine and Eyring formulas.
    
    Args:
        room_dim: Room dimensions [width, depth, height] in meters
        absorption: Average absorption coefficient
    
    Returns:
        rt60_sabine: Reverberation time using Sabine's formula
        rt60_eyring: Reverberation time using Eyring's formula
    """
    # Room volume and surface area
    V = room_dim[0] * room_dim[1] * room_dim[2]  # Volume
    S = 2 * (room_dim[0]*room_dim[1] + room_dim[1]*room_dim[2] + room_dim[0]*room_dim[2])  # Surface area
    
    # Sabine's formula
    rt60_sabine = 0.161 * V / (S * absorption)
    
    # Eyring's formula
    rt60_eyring = 0.161 * V / (-S * np.log(1 - absorption))
    
    return rt60_sabine, rt60_eyring

def calculate_rt60_from_rir(rir, fs, plot):
    # return error with message if rir is empty
    # new function is moved to analysis.py with the same name
    raise ValueError("this function is moved to analysis.py. Apparently this reference is forgotten to be updated. [ege]")

def create_interactive_rir_plot(rirs_dict, Fs, put_rect=True):
    """Create an interactive RIR plot with checkboxes to show/hide different RIRs.

    Args:
        rirs_dict: Dictionary containing RIRs with their labels as keys
        Fs: Sampling frequency
        put_rect: If True, adds a rectangle to highlight early reflections and creates a static plot without checkboxes.
    """
    from matplotlib.widgets import CheckButtons

    # Create the main figure and axis for RIR plot
    if put_rect:
        # Static plot without checkboxes
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    else:
        # Interactive plot with checkboxes
        fig, (ax, ax_check) = plt.subplots(1, 2, gridspec_kw={'width_ratios': [10, 1]}, figsize=(13, 6))

    # Initialize lines dictionary and visibility states
    lines = {}
    visibility = {}
    programmatic_to_display = {
        label: get_display_name(label.split(':')[0].strip(), {}, DISPLAY_NAME_MAP) 
        for label in rirs_dict.keys()
    }
    display_to_programmatic = {v: k for k, v in programmatic_to_display.items()}

    # colors = ["tab:blue", "red", "orange", "cyan"]

    # c = 0
    # alp = 0.7
    # Plot each RIR
    for i, (label, rir) in enumerate(rirs_dict.items()):
        # if c != 0:
        #     alp = 1 # decrease the alpha if you want the second plot more transparent
        # else:
        #     alp = 1
        time_axis = np.arange(len(rir)) / Fs
        display_label = programmatic_to_display[label]
        
        # Get color from central styling map
        method_key = label.split(':')[0].strip()
        color = get_color(method_key, DISPLAY_NAME_MAP)

        line, = ax.plot(time_axis, rir, label=display_label, visible=True, color=color)
        lines[label] = line
        visibility[label] = True
        # c += 1
        # alp *= 0.7

    # Set up the main plot
    # ax.set_title('Room Impulse Response Comparison')
    ax.set_xlabel('Time (s)', fontsize=14)
    ax.set_ylabel('Amplitude', fontsize=14)
    ax.tick_params(labelsize=14)
    ax.grid(True)
    

    if put_rect:
        ax.set_xlim(left=0)  # Remove negative x-axis to save space
        ax.set_xlim(right=time_axis[-1])  # Set right limit to data end
        import matplotlib.patches as patches
        ymin, ymax = ax.get_ylim()

        ax.add_patch(
        patches.Rectangle(
            (0.0045, 0.95),  # x axis start, ymin
            0.032,  # 50 ms for early reflections
            0.08,
            # facecolor="lime",
            facecolor="gold",
            alpha=0.5, #0.3
            linewidth=1,
        )
        )

        ax.add_patch(
            patches.Rectangle(
                (0.021, 0.15),  # x axis start, ymin start
                0.032,  # 50 ms for early reflections
                0.1,
                facecolor="coral", #teal, tomato
                alpha=0.4,
                linewidth=0,
            ))
        
        # Add legend for static plot
        ax.legend(fontsize=13)
        tick_fontsize = 13
        ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)

        # Save figure
        import os
        filename = f'rir_noabs_v1.pdf'
        save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)))
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, filename)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    else:
        # Set up check buttons for toggling visibility (only when put_rect=False)
        labels = list(programmatic_to_display.values())
        actives = [True] * len(labels)

        # Remove the outer box and title from the checkbox area
        ax_check.set_xticks([])  # Hide x-ticks
        ax_check.set_yticks([])  # Hide y-ticks
        for spine in ax_check.spines.values():  # Remove spines (outer box)
            spine.set_visible(False)

        # Position the checkboxes in a good spot
        ax_check.set_position([0.8, 0.4, 0.1, 0.2])  # [left, bottom, width, height]
        check = CheckButtons(
            ax=ax_check,
            labels=labels,
            actives=actives
        )

        def update_visibility(display_label):
            # Toggle visibility of the corresponding line
            prog_label = display_to_programmatic[display_label]
            line = lines[prog_label]
            line.set_visible(not line.get_visible())
            fig.canvas.draw_idle()  # Redraw the figure

            # Update legend
            handles = [line for line in lines.values() if line.get_visible()]
            labels = [line.get_label() for line in lines.values() if line.get_visible()]
            ax.legend(handles, labels)

        # Connect the callback
        check.on_clicked(update_visibility)

        # Add initial legend
        handles = [line for line in lines.values() if line.get_visible()]
        labels = [line.get_label() for line in lines.values() if line.get_visible()]
        ax.legend(handles, labels)

        # Keep a reference to prevent garbage collection
        fig.check = check

    # plt.show(block=True)  # Make sure to block to keep the window interactive
    plt.show(block=False)  # Non-blocking

def create_interactive_edc_plot(rirs_dict, Fs):
    """Create an interactive EDC plot with checkboxes to show/hide different EDCs.
    
    Args:
        rirs_dict: Dictionary containing RIRs with their labels as keys
        Fs: Sampling frequency
    """
    from matplotlib.widgets import CheckButtons
    from . import analysis as an

    # Create the main figure and axis for EDC plot with more space for the plot
    fig, (ax, ax_check) = plt.subplots(1, 2, gridspec_kw={'width_ratios': [10, 1]}, figsize=(13, 6))

    # Initialize lines dictionary and visibility states
    lines = {}
    visibility = {}

    programmatic_to_display = {
        label: get_display_name(label.split(':')[0].strip(), {}, DISPLAY_NAME_MAP) 
        for label in rirs_dict.keys()
    }
    display_to_programmatic = {v: k for k, v in programmatic_to_display.items()}

    # Calculate and plot all EDCs initially
    for label, rir in rirs_dict.items():
        # Calculate EDC without plotting
        edc, _, _ = an.compute_edc(rir, Fs, label=label, plot=False)
        
        # Create time array in seconds
        time = np.arange(len(rir)) / Fs
        
        display_label = programmatic_to_display[label]
        method_key = label.split(':')[0].strip()
        color = get_color(method_key, DISPLAY_NAME_MAP)
        linestyle = get_linestyle(method_key, DISPLAY_NAME_MAP)

        # Plot EDC
        line, = ax.plot(time, edc, label=display_label, alpha=1, color=color, linestyle=linestyle)
        lines[label] = line
        visibility[label] = True

    # Set up the main plot
    ax.set_title('Energy Decay Curve Comparison')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Energy (dB)')
    ax.grid(True)
    ax.legend()
    ax.set_ylim(-65, 5)  # Set y-axis limits similar to the original EDC plot

    # Create CheckButtons
    labels = list(programmatic_to_display.values())
    actives = [True] * len(labels)

    # Remove the outer box and title from the checkbox area
    ax_check.set_xticks([])  # Hide x-ticks
    ax_check.set_yticks([])  # Hide y-ticks
    for spine in ax_check.spines.values():  # Remove spines (outer box)
        spine.set_visible(False)

    # Position the checkboxes in a more compact spot
    ax_check.set_position([0.8, 0.4, 0.1, 0.2])  # [left, bottom, width, height]
    check = CheckButtons(
        ax=ax_check,
        labels=labels,
        actives=actives
    )

    def update_visibility(display_label):
        # Toggle visibility of the corresponding line
        prog_label = display_to_programmatic[display_label]
        line = lines[prog_label]
        line.set_visible(not line.get_visible())
        fig.canvas.draw_idle()  # Redraw the figure

        # Update legend
        handles = [line for line in lines.values() if line.get_visible()]
        labels = [line.get_label() for line in lines.values() if line.get_visible()]
        ax.legend(handles, labels)

    # Connect the callback
    check.on_clicked(update_visibility)

    # Keep a reference to prevent garbage collection
    fig.check = check

    plt.show(block=False)  # Non-blocking

def plot_edc_publication(rirs_dict, Fs, room_name='AES Room',
                         focus_on_early=True, excluded_labels=None,
                         output_path=None, reflection_times=None,
                         legend_ncol=4, legend_fontsize=10, legend_y=-0.12,
                         legend_columnspacing=3.0, legend_handlelength=1.6,
                         legend_handletextpad=0.5,
                         label_fontsize=14, tick_fontsize=13,
                         inset_tick_fontsize=9,
                         xlim=None, ylim=None,
                         inset_xlim_override=None, inset_ylim_override=None):
    """Publication-quality EDC plot with inset, matching the paper_figures.py design.

    Accepts raw RIRs (no pre-computed npz needed). Uses PLOT_CONFIG for axis limits.
    """
    from . import analysis as an

    if excluded_labels is None:
        excluded_labels = []

    plot_config = PLOT_CONFIG.get(room_name, {}).get('edc', {})

    plt.style.use('seaborn-v0_8-paper')
    fig, ax = plt.subplots(figsize=(7.5, 6))

    # Build ordered list following DISPLAY_NAME_MAP key order
    ordered_keys = [k for k in DISPLAY_NAME_MAP.keys()
                    if any(k == l.split(':')[0].strip() for l in rirs_dict.keys())
                    and k not in excluded_labels]

    # Map display-name-map key -> actual rirs_dict key
    key_map = {}
    for rirs_label in rirs_dict.keys():
        base = rirs_label.split(':')[0].strip()
        if base not in key_map:
            key_map[base] = rirs_label

    plotted_keys = [k for k in ordered_keys if k in key_map]

    edc_cache = {}
    for dk in plotted_keys:
        rir = rirs_dict[key_map[dk]]
        edc, _, _ = an.compute_edc(rir, Fs, label=dk, plot=False)
        edc_cache[dk] = edc
        time_axis = np.arange(len(edc)) / Fs
        label = get_display_name(dk, {}, DISPLAY_NAME_MAP)
        ax.plot(time_axis, edc, label=label,
                linestyle=get_linestyle(dk, DISPLAY_NAME_MAP),
                color=get_color(dk, DISPLAY_NAME_MAP))

    if reflection_times:
        plot_reflection_vertical_lines(ax, reflection_times)

    ax.set_xlabel("Time (s)", fontsize=label_fontsize)
    ax.set_ylabel("Energy (dB)", fontsize=label_fontsize)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
    ax.grid(True, linestyle='--', alpha=0.6, linewidth=0.5)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if focus_on_early:
        ax.set_xlim(plot_config.get('main_xlim_focused'))
        ax.set_ylim(plot_config.get('main_ylim_focused'))
        axins_xlim = plot_config.get('main_xlim_full')
        axins_ylim = plot_config.get('main_ylim_full')
    else:
        ax.set_xlim(plot_config.get('main_xlim_full'))
        ax.set_ylim(plot_config.get('main_ylim_full'))
        axins_xlim = plot_config.get('inset_xlim')
        axins_ylim = plot_config.get('inset_ylim')

    # Explicit arguments win over PLOT_CONFIG
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    if inset_xlim_override is not None:
        axins_xlim = inset_xlim_override
    if inset_ylim_override is not None:
        axins_ylim = inset_ylim_override

    inset_rect = plot_config.get('inset_rect')
    if inset_rect and axins_xlim and axins_ylim:
        axins = ax.inset_axes(inset_rect)
        for dk in plotted_keys:
            edc = edc_cache[dk]
            time_axis = np.arange(len(edc)) / Fs
            axins.plot(time_axis, edc,
                       linestyle=get_linestyle(dk, DISPLAY_NAME_MAP),
                       color=get_color(dk, DISPLAY_NAME_MAP),
                       linewidth=1)
        axins.set_xlim(axins_xlim)
        axins.set_ylim(axins_ylim)
        axins.grid(True, linestyle='--', alpha=0.6, linewidth=0.5)
        axins.tick_params(axis='x', labelsize=inset_tick_fontsize)
        axins.tick_params(axis='y', labelsize=inset_tick_fontsize)
        if focus_on_early:
            axins.yaxis.set_major_locator(plt.MultipleLocator(20))
            axins.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        else:
            axins.yaxis.set_major_locator(plt.MultipleLocator(2))
            axins.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.indicate_inset_zoom(axins, edgecolor="black")

    leg = ax.legend(loc='upper left', bbox_to_anchor=(0.0, legend_y, 1.0, 0.0),
              mode='expand', borderaxespad=0.,
              fancybox=True, shadow=True, ncol=legend_ncol,
              fontsize=legend_fontsize,
              columnspacing=legend_columnspacing,
              handlelength=legend_handlelength,
              handletextpad=legend_handletextpad)
    # leg.get_frame().set_linewidth(0.6)
    # leg.get_frame().set_edgecolor('grey')

    fig.tight_layout(rect=[0, 0.01, 1, 1])

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {output_path}")

    plt.show(block=False)


def plot_ned_publication(rirs_dict, Fs, room_name='AES Room',
                         show_inset=True, excluded_labels=None,
                         output_path=None, reflection_times=None,
                         legend_ncol=4, legend_fontsize=10, legend_y=-0.12,
                         legend_columnspacing=3.0, legend_handlelength=1.6,
                         legend_handletextpad=0.5,
                         label_fontsize=14, tick_fontsize=13,
                         inset_tick_fontsize=13,
                         xlim=None, ylim=None,
                         inset_xlim_override=None, inset_ylim_override=None):
    """Publication-quality NED plot matching the paper_figures_ned.py design.

    Accepts raw RIRs. Uses PLOT_CONFIG for axis limits and DISPLAY_NAME_MAP for
    consistent colors/linestyles across EDC and NED figures.
    Set show_inset=False to skip the zoomed inset panel.
    """
    from . import EchoDensity as ned_module

    if excluded_labels is None:
        excluded_labels = []

    plot_config = PLOT_CONFIG.get(room_name, {}).get('ned', {})

    plt.style.use('seaborn-v0_8-paper')
    fig, ax = plt.subplots(figsize=(7.5, 6))

    # Follow DISPLAY_NAME_MAP key order, same as EDC plot
    ordered_keys = [k for k in DISPLAY_NAME_MAP.keys()
                    if any(k == l.split(':')[0].strip() for l in rirs_dict.keys())
                    and k not in excluded_labels]

    key_map = {}
    for rirs_label in rirs_dict.keys():
        base = rirs_label.split(':')[0].strip()
        if base not in key_map:
            key_map[base] = rirs_label

    plotted_keys = [k for k in ordered_keys if k in key_map]

    ned_cache = {}
    for dk in plotted_keys:
        rir = rirs_dict[key_map[dk]]
        ned_profile = ned_module.echoDensityProfile(rir, fs=Fs)
        ned_cache[dk] = ned_profile
        time_axis = np.arange(len(ned_profile)) / Fs
        label = get_display_name(dk, {}, DISPLAY_NAME_MAP)
        ax.plot(time_axis, ned_profile, label=label,
                linestyle=get_linestyle(dk, DISPLAY_NAME_MAP),
                color=get_color(dk, DISPLAY_NAME_MAP),
                linewidth=1.5)

    ax.set_xlabel('Time (s)', fontsize=label_fontsize)
    ax.set_ylabel('Normalized Echo Density', fontsize=label_fontsize)
    ax.grid(True, which='both', linestyle='--', alpha=0.6, linewidth=0.5)
    ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)

    if plot_config.get('main_xlim'):
        ax.set_xlim(plot_config['main_xlim'])
    if plot_config.get('main_ylim'):
        ax.set_ylim(plot_config['main_ylim'])

    # Explicit arguments win over PLOT_CONFIG
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    if reflection_times:
        plot_reflection_vertical_lines(ax, reflection_times)

    if show_inset and plot_config.get('inset_rect'):
        axins = ax.inset_axes(plot_config['inset_rect'])
        for dk in plotted_keys:
            ned_profile = ned_cache[dk]
            time_axis = np.arange(len(ned_profile)) / Fs
            axins.plot(time_axis, ned_profile,
                       linestyle=get_linestyle(dk, DISPLAY_NAME_MAP),
                       color=get_color(dk, DISPLAY_NAME_MAP),
                       linewidth=1.5)
        if inset_xlim_override is not None:
            axins.set_xlim(inset_xlim_override)
        elif plot_config.get('inset_xlim'):
            axins.set_xlim(plot_config['inset_xlim'])
        if inset_ylim_override is not None:
            axins.set_ylim(inset_ylim_override)
        elif plot_config.get('inset_ylim'):
            axins.set_ylim(plot_config['inset_ylim'])
        axins.grid(True, linestyle='--', alpha=0.6, linewidth=0.5)
        axins.tick_params(axis='both', labelsize=inset_tick_fontsize)
        ax.indicate_inset_zoom(axins, edgecolor="black")

    ax.legend(loc='upper left', bbox_to_anchor=(0.0, legend_y, 1.0, 0.0),
              mode='expand', borderaxespad=0.0,
              fancybox=True, shadow=True, ncol=legend_ncol,
              fontsize=legend_fontsize,
              columnspacing=legend_columnspacing,
              handlelength=legend_handlelength,
              handletextpad=legend_handletextpad)
    fig.tight_layout(rect=[0, 0.01, 1, 1])

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {output_path}")

    plt.show(block=False)


def create_unified_interactive_plot(rirs_dict, Fs, room_parameters=None, reflection_times=None):
    """Create a unified interactive plot with RIR and EDC side by side, and NED below, sharing synchronized checkboxes.

    Args:
        rirs_dict: Dictionary containing RIRs with their labels as keys
        Fs: Sampling frequency
        room_parameters: Dictionary containing room parameters including dimensions and display_name
        reflection_times: Dictionary containing arrival times for different reflection orders
    """
    from matplotlib.widgets import CheckButtons
    from . import analysis as an
    from . import EchoDensity as ned

    num_rirs_total = len(rirs_dict)
    initial_legend_fontsize = None
    if num_rirs_total <= 5:
        initial_legend_ncol = num_rirs_total if num_rirs_total > 0 else 1
    elif num_rirs_total <= 10:
        initial_legend_ncol = 5
    elif num_rirs_total <= 18: # max 3 rows for up to 18 items with 6 cols
        initial_legend_ncol = 6
    else: # many items
        initial_legend_ncol = 8 # try to fit more horizontally

    if num_rirs_total > 16:
        initial_legend_fontsize = 'small'

    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    # Adjust constrained_layout padding
    fig.set_constrained_layout_pads(w_pad=2/72, h_pad=2/72, hspace=0.02, wspace=0.02)

    # Adjusted GridSpec: 3 rows (NED/EDC, Legend, RIR), 3 columns (plot, plot, checkboxes)
    # Increased height for legend row
    gs = plt.GridSpec(3, 3, height_ratios=[0.40, 0.18, 0.42], width_ratios=[1, 1, 0.2])
    
    ax_ned = fig.add_subplot(gs[0, 0])
    ax_edc = fig.add_subplot(gs[0, 1])
    # Legend container in the middle row, spanning plot columns
    ax_legend_container = fig.add_subplot(gs[1, 0:2])
    ax_legend_container.axis('off') # Hide axes for the legend container
    # RIR plot in the bottom row, spanning plot columns
    ax_rir = fig.add_subplot(gs[2, 0:2])
    # Checkboxes span all rows in the third column
    ax_check = fig.add_subplot(gs[:, 2])

    # Add room information at the top
    if room_parameters is not None:
        rp = room_parameters
        room_name = room_parameters.get('display_name', 'Custom Room')
        src = rp["source x"], rp["source y"], rp["source z"]
        mic = rp["mic x"], rp["mic y"], rp["mic z"]
        room_info = f"**{room_name}: {rp['width']}×{rp['depth']}×{rp['height']}m \
                    Source: {src[0]:.2f}m, {src[1]:.2f}m, {src[2]:.2f}m \
                    Microphone: {mic[0]:.2f}m, {mic[1]:.2f}m, {mic[2]:.2f}m  **"
        fig.suptitle(room_info, fontsize=12)

    # Initialize lines dictionaries for all plots
    rir_lines = {}
    edc_lines = {}
    ned_lines = {}
    visibility = {}

    # Plot all RIRs, EDCs, and NEDs initially
    for label, rir in rirs_dict.items():
        # Create time arrays in seconds
        time = np.arange(len(rir)) / Fs
        
        # Plot RIR
        rir_line, = ax_rir.plot(time, rir, label=label, alpha=0.7)
        rir_lines[label] = rir_line
        
        # Calculate and plot EDC
        edc, time, _ = an.compute_edc(rir, Fs, label=label, plot=False)
        
        edc_line, = ax_edc.plot(time, edc, label=label, alpha=0.7)
        edc_lines[label] = edc_line
        
        # Calculate and plot NED
        echo_density = ned.echoDensityProfile(rir, fs=Fs)
        ned_time = np.arange(len(echo_density)) / Fs
        ned_line, = ax_ned.plot(ned_time, echo_density, label=label, alpha=0.7)
        ned_lines[label] = ned_line
        
        visibility[label] = True

    # Add vertical lines for reflection arrival times if provided
    if reflection_times is not None:
        colors = ['red', 'blue', 'green']  # Colors for 1st, 2nd, and 3rd order reflections
        order_map = {
            'first_order': 1,
            'second_order': 2,
            'third_order': 3
        }
        for order_name, time in reflection_times.items():
            if time is not None:  # Only plot if time exists
                order_num = order_map.get(order_name)
                if order_num is not None:
                    time_sec = time  # time is already in seconds
                    color = colors[order_num - 1]
                    
                    # Add vertical lines to RIR plot (without label)
                    ax_rir.axvline(x=time_sec, color=color, linestyle='--', alpha=0.3)
                    # Add text annotation
                    ax_rir.text(time_sec - 0.02, 0.95, f'N={order_num}',
                              color=color, alpha=0.3, transform=ax_rir.get_xaxis_transform(),
                              verticalalignment='top')
                    
                    # Add vertical lines to EDC plot (without label)
                    ax_edc.axvline(x=time_sec, color=color, linestyle='--', alpha=0.3)
                    # Add text annotation
                    ax_edc.text(time_sec - 0.02, 0.95, f'N={order_num}',
                              color=color, alpha=0.3, transform=ax_edc.get_xaxis_transform(),
                              verticalalignment='top')

                    # Add vertical lines to NED plot (without label)
                    ax_ned.axvline(x=time_sec, color=color, linestyle='--', alpha=0.3)
                    # Add text annotation
                    ax_ned.text(time_sec - 0.02, 0.95, f'N={order_num}',
                              color=color, alpha=0.3, transform=ax_ned.get_xaxis_transform(),
                              verticalalignment='top')

    # Set up the RIR plot
    ax_rir.set_title('Room Impulse Response Comparison')
    ax_rir.set_xlabel('Time (s)')
    ax_rir.set_ylabel('Amplitude')
    ax_rir.grid(True)
    # ax_rir.legend() # Removed individual legend

    # Set up the EDC plot
    ax_edc.set_title('Energy Decay Curve Comparison')
    ax_edc.set_xlabel('Time (s)')
    ax_edc.set_ylabel('Energy (dB)')
    ax_edc.grid(True)
    # ax_edc.legend(loc='upper right', ncol=initial_legend_ncol, fontsize=initial_legend_fontsize) # Removed
    ax_edc.set_ylim(-65, 5)

    # Set up the NED plot
    ax_ned.set_title('Normalized Echo Density')
    ax_ned.set_xlabel('Time (s)')
    ax_ned.set_ylabel('Normalized Echo Density')
    ax_ned.grid(True)
    # ax_ned.legend(loc='upper right', ncol=initial_legend_ncol, fontsize=initial_legend_fontsize) # Removed
    # ax_ned.set_xscale('log')
    #ax_ned.set_xlim(left=100/Fs)  # Convert sample index to time

    # Create shared legend
    all_handles = [rir_lines[label] for label in rirs_dict.keys() if label in rir_lines and rir_lines[label].get_visible()]
    all_labels = [label for label in rirs_dict.keys() if label in rir_lines and rir_lines[label].get_visible()]
    if all_handles:
        fig.shared_legend = ax_legend_container.legend(
            all_handles, all_labels, 
            loc='center', 
            ncol=initial_legend_ncol, 
            fontsize=initial_legend_fontsize,
            frameon=False
        )

    # Create CheckButtons
    labels = list(rirs_dict.keys())
    actives = [True] * len(labels)

    # Wrap checkbox labels so long experiment names do not overflow the panel
    max_label_chars = 28
    wrapped_labels = []
    label_lookup = {}
    for label in labels:
        wrapped = textwrap.fill(label, width=max_label_chars)
        # Ensure uniqueness even if wrapped strings collide by appending zero-width spaces
        while wrapped in label_lookup:
            wrapped += "\u200b"
        wrapped_labels.append(wrapped)
        label_lookup[wrapped] = label

    # Remove the outer box and title from the checkbox area
    ax_check.set_xticks([])
    ax_check.set_yticks([])
    for spine in ax_check.spines.values():
        spine.set_visible(False)

    # Position the checkboxes
    # ax_check.set_position([0.85, 0.4, 0.1, 0.2]) # Commented out to let GridSpec and tight_layout manage
    check = CheckButtons(
        ax=ax_check,
        labels=wrapped_labels,
        actives=actives
    )

    def update_visibility(wrapped_label):
        label = label_lookup[wrapped_label]
        # Toggle visibility of the corresponding lines in all plots
        rir_line = rir_lines[label]
        edc_line = edc_lines[label]
        ned_line = ned_lines[label]
        
        rir_line.set_visible(not rir_line.get_visible())
        edc_line.set_visible(not edc_line.get_visible())
        ned_line.set_visible(not ned_line.get_visible())
        
        num_visible_labels = sum(1 for line in rir_lines.values() if line.get_visible())
        
        updated_legend_fontsize = None
        if num_visible_labels <= 5:
            updated_legend_ncol = num_visible_labels if num_visible_labels > 0 else 1
        elif num_visible_labels <= 10:
            updated_legend_ncol = 5 
        elif num_visible_labels <= 18:
            updated_legend_ncol = 6
        else: # > 18
            updated_legend_ncol = 8

        if num_visible_labels > 16:
            updated_legend_fontsize = 'small'

        # Remove old shared legend if it exists
        if hasattr(fig, 'shared_legend') and fig.shared_legend:
            fig.shared_legend.remove()
            fig.shared_legend = None
        
        # Update shared legend
        visible_handles = [line for line in rir_lines.values() if line.get_visible()]
        visible_labels = [line.get_label() for line in rir_lines.values() if line.get_visible()]
        
        if visible_handles: # Only create legend if there are visible items
            fig.shared_legend = ax_legend_container.legend(
                visible_handles, visible_labels, 
                loc='center', 
                ncol=updated_legend_ncol, 
                fontsize=updated_legend_fontsize,
                frameon=False
            )
        
        fig.canvas.draw_idle()

    # Connect the callback
    check.on_clicked(update_visibility)

    # Keep a reference to prevent garbage collection
    fig.check = check

    plt.show(block=False)
