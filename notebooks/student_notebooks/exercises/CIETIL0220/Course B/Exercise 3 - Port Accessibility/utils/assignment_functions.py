import hashlib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import pickle
import json
import numpy as np
from dask.distributed import as_completed
import ipywidgets as widgets
from IPython.display import display
import folium
import shapely
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import math
from opentnsim.graph.visualizations import plot_graph_folium
from pathlib import Path

RESULTS_FILE = Path("saved_answers/simulation_results.pkl")
LAYOUT_FILE = Path("saved_answers/simulated_chamber_layouts.json")

def generate_seed(master_seed, vessel_class, parameter):
    """
    Generate a deterministic, unique seed for each
    vessel class and parameter.
    """
    key = f"{master_seed}_{vessel_class}_{parameter}"
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return seed
    
def plot_vessel_interarrival_distribution(simulation, bins=20):
    vessels = simulation.env.vessels

    arrival_times = (
        pd.to_datetime(vessels['arrival_time_at_port'])
        .dropna()
        .sort_values()
    )

    interarrival_times = arrival_times.diff().dropna()
    interarrival_hours = interarrival_times.dt.total_seconds() / 3600

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        interarrival_hours,
        bins=bins,
        color='C0',
        alpha=1,
        edgecolor='black'
    )

    ax.set_xlabel('Interarrival time (hours)')
    ax.set_ylabel('Number of occurrences')
    ax.set_title('Distribution of vessel interarrival times')
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.show()
    
def plot_fleet_distribution(simulation):
    vessels = simulation.env.vessels
    vessel_order = ['coastal', 'gp', 'handysize', 'mr', 'lr1', 'lr2', 'suezmax']

    occurrences = (
        vessels['vessel_type']
        .value_counts()
        .reindex(vessel_order, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        occurrences.index,
        occurrences.values,
        color=[f'C{i}' for i in range(len(vessel_order))]
    )
    
    # Add percentage labels
    ax.bar_label(bars, fmt='%.1f%%', padding=3)

    ax.set_xlabel('Vessel type')
    ax.set_ylabel('Number of vessels')
    ax.set_title('Vessel occurrences by type')

    plt.tight_layout()
    plt.show()

import matplotlib.pyplot as plt

def plot_vessel_parameter_relation(simulation, parameter_1='L', parameter_2='B'):
    vessels = simulation.env.vessels
    vessel_order = ['coastal', 'gp', 'handysize', 'mr', 'lr1', 'lr2', 'suezmax']

    color_map = {
        vessel_type: f'C{i}'
        for i, vessel_type in enumerate(vessel_order)
    }

    for parameter in [parameter_1, parameter_2]:
        if pd.api.types.is_timedelta64_dtype(vessels[parameter]):
            vessels[parameter] = vessels[parameter].dt.total_seconds() / 3600

    fig, ax = plt.subplots(figsize=(9, 6))

    for vessel_type in vessel_order:
        subset = vessels[vessels['vessel_type'] == vessel_type]

        ax.scatter(
            subset[parameter_1],
            subset[parameter_2],
            color=color_map[vessel_type],
            label=vessel_type,
            alpha=0.8
        )

    ax.set_xlabel(parameter_1)
    ax.set_ylabel(parameter_2)
    ax.legend(title='Vessel type')
    ax.set_title('Vessel positions by type')
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()
    
    
def plot_vessel_parameter_distribution(simulation, parameter='L', bins=20):
    vessels = simulation.env.vessels
    vessel_order = ['coastal', 'gp', 'handysize', 'mr', 'lr1', 'lr2', 'suezmax']

    color_map = {
        vessel_type: f'C{i}'
        for i, vessel_type in enumerate(vessel_order)
    }

    values = vessels[parameter]

    if pd.api.types.is_timedelta64_dtype(values):
        values = values.dt.total_seconds() / 3600
        vessels = vessels.copy()
        vessels[parameter] = values

    data = [
        vessels.loc[vessels['vessel_type'] == vessel_type, parameter].dropna()
        for vessel_type in vessel_order
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(
        data,
        bins=bins,
        stacked=True,
        color=[color_map[v] for v in vessel_order],
        label=vessel_order,
        alpha=1,
        edgecolor='black'
    )

    ax.set_xlabel(parameter)
    ax.set_ylabel('Number of vessels')
    ax.set_title(f'Distribution of vessel {parameter}')
    ax.legend(title='Vessel type')
    ax.grid(axis='y', alpha=0.2)

    plt.tight_layout()
    plt.show()
    

def plot_network(simulation):
    path = Path.cwd()
    anchorage_areas = gpd.read_file(path / 'data/anchorage_area.geojson')
    separation_zones = gpd.read_file(path / 'data/separation_zone.geojson')
    separation_boundaries = gpd.read_file(path / 'data/separation_boundary.geojson')
    berths = gpd.read_file(path / 'data/berths_PoR.geojson')

    # Create a single map
    m = plot_graph_folium(simulation.env.graph, longitude=4.25, latitude=51.95, zoom_start=8)

    folium.GeoJson(
        separation_zones,
        name="Separation zones",
        style_function=lambda feature: {
            "color": "indigo",
            "weight": 2,
            "fillColor": "indigo",
            "fillOpacity": 1.0,
        }
    ).add_to(m)

    folium.GeoJson(
        separation_boundaries,
        name="Separation boundaries",
        style_function=lambda feature: {
            "color": "indigo",
            "weight": 2,
            "fillColor": "indigo",
            "fillOpacity": 1.0,
        }
    ).add_to(m)

    folium.GeoJson(
        berths,
        name="Berths",
        style_function=lambda feature: {
            "color": "black",
            "weight": 2,
            "fillColor": "black",
            "fillOpacity": 0.5,
        }
    ).add_to(m)
    
    folium.GeoJson(
        anchorage_areas,
        name="Anchorage areas",
        style_function=lambda feature: {
            "color": "pink",
            "weight": 2,
            "fillColor": "pink",
            "fillOpacity": 0.5,
        }
    ).add_to(m)

    from branca.element import Element

    legend_html = """
    <div style="
        position: fixed;
        bottom: 40px;
        left: 40px;
        width: 190px;
        z-index: 9999;
        background-color: white;
        border: 2px solid grey;
        border-radius: 6px;
        padding: 10px;
        font-size: 14px;
    ">
        <b>Legend</b>
        <br><br>

        <i style="
            background: indigo;
            width: 15px;
            height: 15px;
            display: inline-block;
            margin-right: 8px;
        "></i>
        Separation zones
        <br><br>

        <i style="
            background: pink;
            width: 15px;
            height: 15px;
            display: inline-block;
            margin-right: 8px;
        "></i>
        Anchorage areas
    </div>
    """

    legend_html = """
    <div style="
        position: fixed;
        top: 20px;
        right: 20px;
        width: 210px;
        z-index: 9999;
        background-color: white;
        border: 2px solid grey;
        border-radius: 6px;
        padding: 10px;
        font-size: 13px;
    ">
        <b>Legend</b>
        <br><br>

        <span style="
            background: indigo;
            width: 15px;
            height: 15px;
            display: inline-block;
            margin-right: 8px;
        "></span>
        Separation zones / boundaries

        <br><br>

        <span style="
            background: pink;
            width: 15px;
            height: 15px;
            display: inline-block;
            margin-right: 8px;
        "></span>
        Anchorage areas

        <br><br>

        <span style="
            background: black;
            width: 15px;
            height: 15px;
            display: inline-block;
            margin-right: 8px;
        "></span>
        Berths

        <br><br>

        <span style="
            background: none;
            border-top: 3px solid violet;
            width: 20px;
            display: inline-block;
            margin-right: 8px;
            vertical-align: middle;
        "></span>
        Waterway edges

        <br><br>

        <span style="
            background: purple;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 13px;
            margin-left: 5px;
        "></span>
        Waterway nodes

    </div>
    """

    m.get_root().html.add_child(Element(legend_html))

    return m

def calculate_draught(
    loading_factor,
    T_loaded,
    T_unloaded,
):
    return (
        T_unloaded
        + loading_factor * (T_loaded - T_unloaded)
    )

def classify_vessels(df, chambers):

    df_copy = df.copy()
    df_copy['arrival_time'] = pd.to_datetime(df_copy['arrival_time'])

    # Find all compatible chambers
    def compatible_chambers(row):
        return [
            i + 1
            for i, chamber in enumerate(chambers)
            if (
                row['L'] <= chamber['L'] and
                row['B'] <= chamber['B'] and
                row['T'] <= chamber['T']
            )
        ]

    df_copy['compatible_chambers'] = df_copy.apply(
        compatible_chambers, axis=1
    )

    # Check that every vessel fits in at least one chamber
    unclassified = df_copy[
        df_copy['compatible_chambers'].apply(len) == 0
    ]

    if not unclassified.empty:
        raise ValueError(
            f"{len(unclassified)} vessels do not fit in any chamber."
        )

    # Calculate chamber volumes
    chamber_volumes = {
        i + 1: c['L'] * c['B'] * c['T']
        for i, c in enumerate(chambers)
    }

    # Sort vessels chronologically
    df_copy = df_copy.sort_values('arrival_time').copy()

    # Initialize assigned vessel counts
    chamber_counts = {
        i + 1: 0
        for i in range(len(chambers))
    }

    # Assign vessels to compatible chambers with the
    # lowest number of previously assigned vessels
    assigned_groups = []

    for _, row in df_copy.iterrows():

        compatible = row['compatible_chambers']

        selected_chamber = min(
            compatible,
            key=lambda g: (
                chamber_counts[g],
                chamber_volumes[g]
            )
        )

        assigned_groups.append(selected_chamber)

        # Update chamber vessel count
        chamber_counts[selected_chamber] += 1

    df_copy['group'] = assigned_groups

    # Interarrival times based on assigned chamber
    df_copy['interarrival_time_group'] = (
        df_copy.groupby('group')['arrival_time']
        .diff()
        .dt.total_seconds() / 60
    )

    # Assigned chamber statistics
    assigned_stats = (
        df_copy.groupby('group')
        .agg(
            mean_interarrival_grouped_vessels=(
                'interarrival_time_group', 'mean'
            ),
            group_size=('group', 'size')
        )
    )

    # Interarrival times based on all compatible chambers
    expanded = df_copy.explode('compatible_chambers')

    expanded['compatible_chambers'] = (
        expanded['compatible_chambers'].astype(int)
    )

    expanded['interarrival_time_compatible_vessels'] = (
        expanded.groupby('compatible_chambers')['arrival_time']
        .diff()
        .dt.total_seconds() / 60
    )

    # Compatible chamber statistics
    compatible_stats = (
        expanded.groupby('compatible_chambers')
        .agg(
            mean_interarrival_compatible_vessels=(
                'interarrival_time_compatible_vessels', 'mean'
            ),
            nr_compatible_vessels =('arrival_time', 'size')
        )
    )

    # All chamber numbers
    all_groups = range(1, len(chambers) + 1)

    # Ensure all chambers are included
    interarrival_stats = (
        assigned_stats
        .reindex(all_groups)
        .join(compatible_stats.reindex(all_groups))
        .rename_axis('group')
        .reset_index()
    )

    return df_copy, interarrival_stats

def create_3d_scatter_plot(df):

    fig = px.scatter_3d(
        df,
        x='L',
        y='B',
        z='T',
        color='group', 
        hover_data=['class', 'direction', 'arrival_time'],
        opacity=0.75,
        title='3D Vessel Clustering',
        labels={
            'L': 'Length (m)',
            'B': 'Beam (m)',
            'T': 'Draught (m)'
        }
    )

    fig.update_traces(marker=dict(size=4))

    fig.update_layout(
        width=1000,
        height=750,
        scene=dict(
            xaxis_title='Length (m)',
            yaxis_title='Beam (m)',
            zaxis_title='Draught (m)'
        )
    )

    fig.show()

def load_simulation_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_simulation_results(simulation_results):
    temp_file = RESULTS_FILE.with_suffix(".tmp")

    with open(temp_file, "wb") as f:
        pickle.dump(simulation_results, f)

    temp_file.replace(RESULTS_FILE)

def load_layouts():
    if LAYOUT_FILE.exists():
        with open(LAYOUT_FILE, "r") as f:
            return json.load(f)
    return {}

def save_layouts(chamber_layouts):
    with open(LAYOUT_FILE, "w") as f:
        json.dump(chamber_layouts, f, indent=4)

def add_layout(chamber_layouts, chambers):

    # Check whether this exact configuration already exists
    for layout_name, existing_chambers in chamber_layouts.items():

        if existing_chambers == chambers:
            return layout_name

    # Find next available layout number
    layout_numbers = [
        int(name.split()[-1])
        for name in chamber_layouts
        if name.startswith("Layout ")
    ]

    layout_number = max(layout_numbers, default=0) + 1
    layout_name = f"Layout {layout_number}"

    # Add and save new layout
    chamber_layouts[layout_name] = chambers
    save_layouts(chamber_layouts)

    return layout_name
    
def generate_lock_layouts(nr_layouts, chamber_ranges):
    chamber_layouts = load_layouts()
    
    rng = np.random.default_rng()

    max_attempts = nr_layouts * 10
    added_layouts = []

    steps = {
        'L': 5,
        'B': 1,
        'T': 0.5,
    }

    for _ in range(max_attempts):

        if len(added_layouts) >= nr_layouts:
            break

        chambers = []

        for ranges in chamber_ranges:

            chamber = {}

            for dimension in ['L', 'B', 'T']:

                lower, upper = ranges[dimension]
                step = steps[dimension]

                # Generate allowed values within the range
                min_value = np.ceil(lower / step) * step
                max_value = np.floor(upper / step) * step

                possible_values = np.arange(
                    min_value,
                    max_value + step * 0.5,
                    step
                )

                if len(possible_values) == 0:
                    raise ValueError(
                        f"No possible values for {dimension}: "
                        f"range=({lower}, {upper}), step={step}"
                    )

                # Randomly select a value
                value = rng.choice(possible_values)

                # Preserve the appropriate numeric type
                chamber[dimension] = (
                    float(value) if dimension == 'T' else int(value)
                )

            chambers.append(chamber)

        # Check for duplicates
        if chambers in chamber_layouts.values():
            continue

        # Add new layout
        layout_name = add_layout(chamber_layouts, chambers)
        added_layouts.append(layout_name)
        
    from statistics import mean
    chamber_layouts = load_layouts()

    print("NUMBER OF LAYOUTS GENERATED")
    print(len(chamber_layouts))

    chamber_counts = [len(chambers) for chambers in chamber_layouts.values()]

    print("\nNUMBER OF LOCK CHAMBERS")
    print(f"Minimum: {min(chamber_counts)}")
    print(f"Maximum: {max(chamber_counts)}")
    print(f"Average: {mean(chamber_counts):.2f}")

    # Collect all individual chamber dimensions
    all_chambers = [
        chamber
        for chambers in chamber_layouts.values()
        for chamber in chambers
    ]

    print("\nINDIVIDUAL LOCK CHAMBER DIMENSIONS")

    for dimension in ["L", "B", "T"]:
        values = [chamber[dimension] for chamber in all_chambers]

        print(
            f"{dimension}: "
            f"Minimum = {min(values)}, "
            f"Maximum = {max(values)}, "
            f"Average = {mean(values):.2f}"
        )
    
    return chamber_layouts

def format_chambers(chambers):
    return "<br>".join(
        f"Chamber {i}: L={c['L']}, B={c['B']}, T={c['T']}"
        for i, c in enumerate(chambers, start=1)
    )
    
    
def plot_simulation_results(results, pareto_front):
    fig = px.scatter(
        results,
        x='Building cost proxy',
        y='Average vessel delay',
        color='Number of lock chambers',
        custom_data=['Layout', 'Chamber dimensions'],
        title='Trade-off curve: vessel delay vs. building cost',
        labels={
            'Building cost proxy': 'Building cost proxy',
            'Average vessel delay': 'Average vessel delay',
            'Number of lock chambers': 'Lock chambers'
        },
        color_discrete_sequence=px.colors.sample_colorscale(
            'Viridis', [0, 0.5, 1]
        ),
        category_orders={
            'Number of lock chambers': sorted(
                results['Number of lock chambers'].unique(),
                key=int
            )
        }
    )

    fig.add_trace(
        go.Scatter(
            x=pareto_front['Building cost proxy'],
            y=pareto_front['Average vessel delay'],
            mode='lines',
            name='Pareto frontier',
            line=dict(
                color='black',
                width=2.0,
                dash='dash'
            ),
            hoverinfo='skip'
        )
    )

    fig.update_traces(
        textposition='top center',
        marker=dict(size=12),
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            'Building cost: %{x:,.0f}<br>'
            'Average vessel delay: %{y:.2f} min<br>'
            '<br><b>Lock complex configuration</b><br>'
            '%{customdata[1]}'
            '<extra></extra>'
        )
    )

    fig.update_layout(
        width=1000,
        height=650,
        template='plotly_white',
        showlegend=True,
        legend=dict(
            title='Lock chambers',
            itemsizing='constant'
        )
    )

    fig.show()
    
def get_results(chamber_layouts, futures, nr_vessels_per_side):
    delays = {}
    building_cost_proxies = {}
    
    # Load previously saved results
    simulation_results = load_simulation_results()

    for run, future in enumerate(as_completed(futures)):

        run_name = futures[future]
        lock_dims = chamber_layouts[run_name]

        try:
            sim_results = future.result()
        except:
            continue

        if sim_results is None:
            continue

        total_delay = pd.Timedelta(0, unit="s")
        building_cost_proxy = 0.

        nr_locks = len(sim_results)

        alpha = 200
        beta = 2500
        gamma = 4000000

        for index in range(nr_locks):

            lock_dim = lock_dims[index]

            L = lock_dim['L']
            B = lock_dim['B']
            T = lock_dim['T']

            volume = L * B * T

            surface_area = (
                2 * (L * T) +
                2 * (B * T) +
                L * B
            )

            total_delay += sim_results[index]['Total vessel delay']

            building_cost_proxy += (
                alpha * volume +
                beta * surface_area +
                gamma
            )

        delays[run_name] = (
            total_delay.total_seconds() /
            60 /
            (nr_vessels_per_side * 2)
        )

        building_cost_proxies[run_name] = building_cost_proxy

        # Store results
        simulation_results[run_name] = {
            'Average vessel delay': delays[run_name],
            'Building cost proxy': building_cost_proxies[run_name],
            'Chamber dimensions': lock_dims,
        }

    # Save immediately
    save_simulation_results(simulation_results)
    
    # Load previously saved results
    simulation_results = load_simulation_results()
    return simulation_results
    
def run_simulations_on_cluster(
    client,
    run_simulation, 
    chamber_layouts,
    fleet_composition,
    fleet_data,
    correlation_matrices,
    nr_vessels_per_side,
    mean_arrival_rate,
    ):
        
    # Restart client
    if client.status != "running":
        raise RuntimeError(f"Dask client is not running (status: {client.status}) -> create a new client")
        
    client.restart()

    # Load previously saved results
    simulation_results = load_simulation_results()

    futures = {}
    for layout_name, layout in chamber_layouts.items():
        
        # Skip layouts that already have results
        if layout_name in simulation_results:
            continue

        future = client.submit(
            run_simulation,
            [c['L'] for c in layout],
            [c['B'] for c in layout],
            [c['T'] for c in layout],
            fleet_composition=fleet_composition,
            fleet_data=fleet_data,
            correlation_matrices=correlation_matrices,
            nr_vessels_per_side=nr_vessels_per_side,
            mean_arrival_rate=mean_arrival_rate,
        )

        futures[future] = layout_name
        
    simulation_results = get_results(chamber_layouts, futures, nr_vessels_per_side)
    
    # Build dataframe from all saved simulation results
    results = pd.DataFrame([
        {
            'Layout': layout,
            'Average vessel delay': data['Average vessel delay'],
            'Building cost proxy': data['Building cost proxy'],
            'Chambers': data['Chamber dimensions']
        }
        for layout, data in simulation_results.items()
    ])

    results['Chamber dimensions'] = results['Chambers'].apply(format_chambers)
    results['Number of lock chambers'] = results['Chambers'].apply(len).astype(str)
    
    # Sort by building cost (ascending), then vessel delay (ascending)
    pareto_data = (
        results[['Building cost proxy', 'Average vessel delay', 'Layout']]
        .dropna()
        .sort_values(['Building cost proxy', 'Average vessel delay'])
        .drop_duplicates(subset=['Building cost proxy'], keep='first')
    )

    # Keep only non-dominated solutions
    previous_best = pareto_data['Average vessel delay'].cummin().shift(1)

    pareto_front = pareto_data[
        previous_best.isna() |
        (pareto_data['Average vessel delay'] < previous_best)
    ]
    
    plot_simulation_results(results, pareto_front)
    


# ============================================================
# STUDENT ANSWER SYSTEM
# ============================================================

import ipywidgets as widgets
from IPython.display import display, HTML
from pathlib import Path
import json
import html
from pathlib import Path
import ipykernel
import json

def get_notebook_name():
    """Determine the name of the currently running notebook."""

    try:
        connection_file = Path(ipykernel.get_connection_file())
        kernel_id = connection_file.stem.replace("kernel-", "")

        # Support both Jupyter Server and classic Notebook
        try:
            from jupyter_server.serverapp import list_running_servers
        except ImportError:
            from notebook.notebookapp import list_running_servers

        from urllib.request import Request, urlopen

        for server in list_running_servers():

            try:
                url = server["url"].rstrip("/") + "/api/sessions"

                request = Request(url)

                token = server.get("token", "")

                if token:
                    request.add_header(
                        "Authorization",
                        f"token {token}"
                    )

                with urlopen(request, timeout=3) as response:
                    sessions = json.loads(response.read())

                for session in sessions:

                    if session["kernel"]["id"] == kernel_id:

                        notebook_path = session.get("path")

                        if notebook_path:
                            return Path(notebook_path).stem

            except Exception:
                continue

    except Exception as e:
        print(f"Could not determine notebook name: {e}")

    return "student_answers"

# Folder for all student answers
ANSWER_FOLDER = Path("saved_answers")
ANSWER_FOLDER.mkdir(parents=True, exist_ok=True)

# Separate answer file for each notebook
NOTEBOOK_NAME = get_notebook_name()

ANSWER_FILE = ANSWER_FOLDER / f"{NOTEBOOK_NAME}_answers.json"

def load_answers():
    """Load previously saved student answers."""

    if ANSWER_FILE.exists():
        try:
            return json.loads(
                ANSWER_FILE.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError):
            return {}

    return {}


student_answers = load_answers()
student_answer_widgets = {}


def save_answers():
    """Save answers immediately and safely."""

    temp_file = ANSWER_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            student_answers,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    temp_file.replace(ANSWER_FILE)


def register_answer(answer_id):
    """Register new questions immediately."""

    answer_id = str(answer_id)

    if answer_id not in student_answers:
        student_answers[answer_id] = ""
        save_answers()

    return student_answers[answer_id]


def answer_box(
    answer_id,
    title="! YOUR ANSWER HERE",
    height="120px"
):
    """
    Create a persistent student answer box.

    Answers are saved automatically to JSON.
    """

    answer_id = str(answer_id)

    # Reuse widget if already created
    if answer_id in student_answer_widgets:
        return student_answer_widgets[answer_id]

    # Register question and restore previous answer
    saved_value = register_answer(answer_id)

    textarea = widgets.Textarea(
        value=saved_value,
        placeholder="Type your answer here...",
        layout=widgets.Layout(
            width="100%",
            height=height,
            margin="10px 0"
        )
    )

    heading = widgets.HTML()
    status = widgets.HTML()

    box = widgets.VBox(
        [heading, textarea, status],
        layout=widgets.Layout(
            width="100%",
            border="1px solid #e53935",
            padding="15px"
        )
    )

    box.add_class("student-text-answer")

    def update_display(value):

        if value.strip():

            heading.value = (
                f'<b style="color:#2e7d32;">'
                f'✓ {html.escape(title.lstrip("! "))}'
                f'</b>'
            )

            status.value = (
                '<span style="color:#2e7d32;">'
                'Answer saved</span>'
            )

            box.add_class("answered")

        else:

            heading.value = (
                f'<b style="color:#c62828;">'
                f'{html.escape(title)}</b>'
            )

            status.value = (
                '<span style="color:#666;">'
                'Not answered</span>'
            )

            box.remove_class("answered")

    # Initialize appearance
    update_display(saved_value)

    def on_change(change):

        student_answers[answer_id] = change["new"]

        save_answers()

        update_display(change["new"])

    textarea.observe(on_change, names="value")

    student_answer_widgets[answer_id] = box

    return box


# Initialize styling
display(HTML("""
<style>
.student-text-answer {
    background: #fff0f0;
    border-radius: 8px;
    transition: background 0.2s;
}

.student-text-answer.answered {
    background: #e8f5e9;
    border-color: #43a047 !important;
}
</style>
"""))


# ============================================================
# STUDENT PYTHON CALCULATION BOX
# ============================================================

import ast
import io
import tokenize
import traceback

from IPython import get_ipython
from IPython.display import display, clear_output


student_calculation_widgets = {}


def has_uncommented_code(source):
    """Return True if the source contains something other than comments."""

    ignored_tokens = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
    }

    try:
        for token in tokenize.generate_tokens(
            io.StringIO(source).readline
        ):
            if token.type not in ignored_tokens:
                return True

        return False

    except (tokenize.TokenError, IndentationError):

        return any(
            line.strip() and not line.lstrip().startswith("#")
            for line in source.splitlines()
        )


def calculation_box(
    calculation_id,
    title="! YOUR CALCULATION HERE",
    height="160px"
):
    """
    Create a Python calculation box.

    Student code is saved automatically to the existing JSON file.
    """

    calculation_id = f"calculation:{calculation_id}"

    # Reuse the widget if the cell is run again
    if calculation_id in student_calculation_widgets:
        return student_calculation_widgets[calculation_id]

    # Register calculation and restore saved code
    saved_code = register_answer(calculation_id)

    code_area = widgets.Textarea(
        value=saved_code,
        placeholder="# Write your Python calculation here...",
        layout=widgets.Layout(
            width="100%",
            height=height,
            margin="10px 0"
        )
    )

    heading = widgets.HTML()
    status = widgets.HTML()

    run_button = widgets.Button(
        description="Run calculation",
        button_style="",
        icon="play",
        layout=widgets.Layout(width="160px")
    )

    output = widgets.Output(
        layout=widgets.Layout(
            width="100%",
            padding="8px"
        )
    )

    box = widgets.VBox(
        [heading, code_area, run_button, status, output],
        layout=widgets.Layout(
            width="100%",
            border="1px solid #e53935",
            padding="15px"
        )
    )

    box.add_class("student-text-answer")

    def update_display(source):

        if has_uncommented_code(source):

            heading.value = (
                f'<b style="color:#2e7d32;">'
                f'✓ {html.escape(title.lstrip("! "))}'
                f'</b>'
            )

            status.value = (
                '<span style="color:#2e7d32;">'
                'Code entered</span>'
            )

            box.add_class("answered")

        else:

            heading.value = (
                f'<b style="color:#c62828;">'
                f'{html.escape(title)}</b>'
            )

            status.value = (
                '<span style="color:#666;">'
                'Not answered</span>'
            )

            box.remove_class("answered")

    def on_change(change):

        student_answers[calculation_id] = change["new"]

        save_answers()

        update_display(change["new"])

    def run_calculation(button):

        source = code_area.value

        with output:

            clear_output(wait=True)

            try:

                # Use the notebook's namespace so variables are
                # available to other notebook cells.
                ip = get_ipython()
                namespace = ip.user_ns if ip else globals()

                tree = ast.parse(source)

                # Display the result of the final expression
                if tree.body and isinstance(tree.body[-1], ast.Expr):

                    last_expression = tree.body.pop()

                    if tree.body:
                        exec(
                            compile(
                                tree,
                                "<student calculation>",
                                "exec"
                            ),
                            namespace
                        )

                    expression = ast.Expression(
                        body=last_expression.value
                    )

                    result = eval(
                        compile(
                            ast.fix_missing_locations(expression),
                            "<student calculation>",
                            "eval"
                        ),
                        namespace
                    )

                    if result is not None:
                        display(result)

                else:

                    exec(
                        compile(
                            tree,
                            "<student calculation>",
                            "exec"
                        ),
                        namespace
                    )

            except Exception:
                traceback.print_exc()

    # Set initial appearance
    update_display(saved_code)

    code_area.observe(on_change, names="value")

    run_button.on_click(run_calculation)

    student_calculation_widgets[calculation_id] = box

    # Automatically execute previously saved student code
    if has_uncommented_code(saved_code):

        run_calculation(None)

    return box


# ============================================================
# FINAL NOTEBOOK PROGRESS CHECK
# ============================================================

def check_notebook_progress():

    # Reload latest saved answers
    answers = load_answers()

    # Separate questions and calculations
    questions = {
        key: value
        for key, value in answers.items()
        if not key.startswith("calculation:")
    }

    calculations = {
        key.replace("calculation:", ""): value
        for key, value in answers.items()
        if key.startswith("calculation:")
    }

    def is_answered(value):
        return bool(str(value).strip())

    # Question statistics
    total_questions = len(questions)

    answered_questions = sum(
        is_answered(value)
        for value in questions.values()
    )

    unanswered_questions = [
        key
        for key, value in questions.items()
        if not is_answered(value)
    ]

    # Calculation statistics
    total_calculations = len(calculations)

    answered_calculations = sum(
        is_answered(value)
        for value in calculations.values()
    )

    unanswered_calculations = [
        key
        for key, value in calculations.items()
        if not is_answered(value)
    ]

    # Combined progress
    total_items = total_questions + total_calculations

    completed_items = (
        answered_questions + answered_calculations
    )

    progress = (
        completed_items / total_items * 100
        if total_items > 0 else 0
    )

    # Build unanswered lists
    unanswered_questions_html = "".join(
        f"<li>{html.escape(key)}</li>"
        for key in unanswered_questions
    )

    unanswered_calculations_html = "".join(
        f"<li>{html.escape(key)}</li>"
        for key in unanswered_calculations
    )

    # Display progress report
    display(HTML(f"""
    <div style="
        border:1px solid #ccc;
        border-radius:10px;
        padding:20px;
        margin:15px 0;
        background:#f8f9fa;
    ">

        <h2>Notebook Progress</h2>

        <h1 style="color:#2e7d32;">
            {progress:.1f}%
        </h1>

        <div style="
            background:#ddd;
            height:22px;
            border-radius:10px;
            overflow:hidden;
        ">
            <div style="
                background:#43a047;
                width:{progress}%;
                height:22px;
                border-radius:10px;
            "></div>
        </div>

        <p>
            <b>Overall progress:</b>
            {completed_items} / {total_items} completed
        </p>

        <hr>

        <h3>Written Questions</h3>

        <p>
            Answered: {answered_questions} / {total_questions}
        </p>

        <p>
            Unanswered: {len(unanswered_questions)}
        </p>

        <h3>Python Calculations</h3>

        <p>
            Entered: {answered_calculations} /
            {total_calculations}
        </p>

        <p>
            Unanswered: {len(unanswered_calculations)}
        </p>

        <hr>

        <h3 style="color:#c62828;">
            Questions Still Unanswered
        </h3>

        {f"<ul>{unanswered_questions_html}</ul>"
         if unanswered_questions else
         "<p>All questions have been answered!</p>"}

        <h3 style="color:#c62828;">
            Calculations Still Unanswered
        </h3>

        {f"<ul>{unanswered_calculations_html}</ul>"
         if unanswered_calculations else
         "<p>All calculations have been entered!</p>"}

        <hr>

        <p style="color:#666;font-size:13px;">
            Your answers are automatically saved in
            student_answers.json.
        </p>

    </div>
    """))

    return {
        "progress_percentage": progress,
        "answered_questions": answered_questions,
        "total_questions": total_questions,
        "unanswered_questions": unanswered_questions,
        "answered_calculations": answered_calculations,
        "total_calculations": total_calculations,
        "unanswered_calculations": unanswered_calculations
    }
