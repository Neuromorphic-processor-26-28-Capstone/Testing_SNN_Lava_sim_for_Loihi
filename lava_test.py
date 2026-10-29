import time
import os
import numpy as np
import psutil

from multiprocessing import freeze_support

from lava.proc.lif.process import LIF
from lava.proc.dense.process import Dense
from lava.proc.spiker.process import Spiker
from lava.proc.monitor.process import Monitor

from lava.magma.core.run_conditions import RunSteps
from lava.magma.core.run_configs import Loihi1SimCfg


# ============================================================
# CONFIGURATION
# ============================================================

SIM_STEPS = 1000

INPUT_NEURONS = 100
HIDDEN_NEURONS = 100
OUTPUT_NEURONS = 10

INPUT_PERIOD = 10

# LIF threshold
VTH = 10

# Reproducible random weights
np.random.seed(42)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("LAVA NEUROMORPHIC TEST")
    print("=" * 60)

    print(f"Python PID       : {os.getpid()}")
    print(f"Simulation steps : {SIM_STEPS}")
    print(f"Input neurons    : {INPUT_NEURONS}")
    print(f"Hidden neurons   : {HIDDEN_NEURONS}")
    print(f"Output neurons   : {OUTPUT_NEURONS}")

    # ========================================================
    # CREATE NETWORK
    # ========================================================

    print("\nCreating network...")

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    input_process = Spiker(
        shape=(INPUT_NEURONS,),
        period=INPUT_PERIOD,
        payload=1
    )

    # --------------------------------------------------------
    # HIDDEN LAYER
    # --------------------------------------------------------

    hidden_process = LIF(
        shape=(HIDDEN_NEURONS,),
        du=0,
        dv=0.1,
        bias=0,
        vth=VTH
    )

    # --------------------------------------------------------
    # OUTPUT LAYER
    # --------------------------------------------------------

    output_process = LIF(
        shape=(OUTPUT_NEURONS,),
        du=0,
        dv=0.1,
        bias=0,
        vth=VTH
    )

    # ========================================================
    # CREATE SYNAPSES
    # ========================================================

    print("Creating synapses...")

    # Input -> Hidden
    weights_input_hidden = np.random.uniform(
        low=0,
        high=1,
        size=(
            HIDDEN_NEURONS,
            INPUT_NEURONS
        )
    )

    dense_input_hidden = Dense(
        weights=weights_input_hidden
    )

    # Hidden -> Output
    weights_hidden_output = np.random.uniform(
        low=0,
        high=1,
        size=(
            OUTPUT_NEURONS,
            HIDDEN_NEURONS
        )
    )

    dense_hidden_output = Dense(
        weights=weights_hidden_output
    )

    # ========================================================
    # CONNECT NETWORK
    # ========================================================

    print("Connecting network...")

    input_process.s_out.connect(
        dense_input_hidden.s_in
    )

    dense_input_hidden.a_out.connect(
        hidden_process.a_in
    )

    hidden_process.s_out.connect(
        dense_hidden_output.s_in
    )

    dense_hidden_output.a_out.connect(
        output_process.a_in
    )

    # ========================================================
    # MONITORS
    # ========================================================

    print("Creating monitors...")

    input_monitor = Monitor()
    hidden_monitor = Monitor()
    output_monitor = Monitor()

    input_monitor.probe(
        input_process.s_out,
        num_steps=SIM_STEPS
    )

    hidden_monitor.probe(
        hidden_process.s_out,
        num_steps=SIM_STEPS
    )

    output_monitor.probe(
        output_process.s_out,
        num_steps=SIM_STEPS
    )

    # ========================================================
    # SYSTEM RESOURCE MEASUREMENT
    # ========================================================

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss

    cpu_before = process.cpu_times()

    # ========================================================
    # RUN SIMULATION
    # ========================================================

    print("\nStarting simulation...")

    start_time = time.perf_counter()

    input_process.run(
        condition=RunSteps(
            num_steps=SIM_STEPS
        ),
        run_cfg=Loihi1SimCfg()
    )

    elapsed_time = (
        time.perf_counter()
        -
        start_time
    )

    # ========================================================
    # CPU / MEMORY MEASUREMENTS
    # ========================================================

    cpu_after = process.cpu_times()

    memory_after = process.memory_info().rss

    cpu_time = (
        (cpu_after.user - cpu_before.user)
        +
        (cpu_after.system - cpu_before.system)
    )

    memory_used_mb = (
        memory_after /
        (1024 * 1024)
    )

    # ========================================================
    # GET MONITOR DATA
    # ========================================================

    input_data = input_monitor.get_data()

    hidden_data = hidden_monitor.get_data()

    output_data = output_monitor.get_data()

    # ========================================================
    # LAVA MONITOR STRUCTURE
    #
    # Your Lava installation returns:
    #
    # Input:
    #     Process_0
    #         s_out
    #
    # Hidden:
    #     Process_1
    #         s_out
    #
    # Output:
    #     Process_2
    #         s_out
    # ========================================================

    try:

        input_spike_data = (
            input_data[
                "Process_0"
            ][
                "s_out"
            ]
        )

        hidden_spike_data = (
            hidden_data[
                "Process_1"
            ][
                "s_out"
            ]
        )

        output_spike_data = (
            output_data[
                "Process_2"
            ][
                "s_out"
            ]
        )

    except KeyError as error:

        print("\nERROR READING MONITOR DATA")

        print("\nInput monitor:")
        print(input_data)

        print("\nHidden monitor:")
        print(hidden_data)

        print("\nOutput monitor:")
        print(output_data)

        print(
            f"\nMissing key: {error}"
        )

        input_process.stop()

        return

    # ========================================================
    # SPIKE COUNTS
    # ========================================================

    total_input_spikes = int(
        np.sum(input_spike_data)
    )

    total_hidden_spikes = int(
        np.sum(hidden_spike_data)
    )

    total_output_spikes = int(
        np.sum(output_spike_data)
    )

    total_spikes = (
        total_input_spikes
        +
        total_hidden_spikes
        +
        total_output_spikes
    )

    # ========================================================
    # NETWORK SIZE
    # ========================================================

    total_neurons = (
        INPUT_NEURONS
        +
        HIDDEN_NEURONS
        +
        OUTPUT_NEURONS
    )

    synapses_input_hidden = (
        INPUT_NEURONS
        *
        HIDDEN_NEURONS
    )

    synapses_hidden_output = (
        HIDDEN_NEURONS
        *
        OUTPUT_NEURONS
    )

    total_synapses = (
        synapses_input_hidden
        +
        synapses_hidden_output
    )

    # ========================================================
    # SYNAPTIC OPERATIONS
    #
    # Every presynaptic spike is assumed to activate all
    # outgoing synapses in this dense network.
    # ========================================================

    synaptic_operations = (
        total_input_spikes
        *
        HIDDEN_NEURONS
    ) + (
        total_hidden_spikes
        *
        OUTPUT_NEURONS
    )

    # ========================================================
    # NEURON ACTIVITY
    # ========================================================

    possible_neuron_updates = (
        total_neurons
        *
        SIM_STEPS
    )

    if possible_neuron_updates > 0:

        activity_ratio = (
            total_spikes
            /
            possible_neuron_updates
        )

    else:

        activity_ratio = 0

    sparsity = (
        1
        -
        activity_ratio
    )

    # ========================================================
    # SPIKE RATES
    # ========================================================

    simulation_seconds = (
        SIM_STEPS / 1000
    )

    input_spike_rate = (
        total_input_spikes
        /
        simulation_seconds
    )

    hidden_spike_rate = (
        total_hidden_spikes
        /
        simulation_seconds
    )

    output_spike_rate = (
        total_output_spikes
        /
        simulation_seconds
    )

    # ========================================================
    # REPORT
    # ========================================================

    print("\n")

    print("=" * 60)
    print("SIMULATION RESULTS")
    print("=" * 60)

    # --------------------------------------------------------
    # SIMULATION
    # --------------------------------------------------------

    print("\n--- SIMULATION ---")

    print(
        f"Simulation steps     : "
        f"{SIM_STEPS:,}"
    )

    print(
        f"Simulated time       : "
        f"{simulation_seconds:.3f} s"
    )

    print(
        f"Wall-clock runtime   : "
        f"{elapsed_time:.6f} s"
    )

    if elapsed_time > 0:

        simulation_speed = (
            SIM_STEPS /
            elapsed_time
        )

        print(
            f"Simulation speed     : "
            f"{simulation_speed:,.2f} steps/s"
        )

    # --------------------------------------------------------
    # NETWORK
    # --------------------------------------------------------

    print("\n--- NETWORK ---")

    print(
        f"Input neurons        : "
        f"{INPUT_NEURONS:,}"
    )

    print(
        f"Hidden neurons       : "
        f"{HIDDEN_NEURONS:,}"
    )

    print(
        f"Output neurons       : "
        f"{OUTPUT_NEURONS:,}"
    )

    print(
        f"Total neurons        : "
        f"{total_neurons:,}"
    )

    print(
        f"Input → Hidden synapses : "
        f"{synapses_input_hidden:,}"
    )

    print(
        f"Hidden → Output synapses: "
        f"{synapses_hidden_output:,}"
    )

    print(
        f"Total synapses       : "
        f"{total_synapses:,}"
    )

    # --------------------------------------------------------
    # SPIKES
    # --------------------------------------------------------

    print("\n--- SPIKE ACTIVITY ---")

    print(
        f"Input spikes         : "
        f"{total_input_spikes:,}"
    )

    print(
        f"Hidden spikes        : "
        f"{total_hidden_spikes:,}"
    )

    print(
        f"Output spikes        : "
        f"{total_output_spikes:,}"
    )

    print(
        f"Total spikes         : "
        f"{total_spikes:,}"
    )

    # --------------------------------------------------------
    # SPIKE RATE
    # --------------------------------------------------------

    print("\n--- SPIKE RATES ---")

    print(
        f"Input spikes/sec     : "
        f"{input_spike_rate:,.2f}"
    )

    print(
        f"Hidden spikes/sec    : "
        f"{hidden_spike_rate:,.2f}"
    )

    print(
        f"Output spikes/sec    : "
        f"{output_spike_rate:,.2f}"
    )

    # --------------------------------------------------------
    # SYNAPTIC ACTIVITY
    # --------------------------------------------------------

    print("\n--- SYNAPTIC ACTIVITY ---")

    print(
        f"Synaptic operations  : "
        f"{synaptic_operations:,}"
    )

    if elapsed_time > 0:

        synops_per_second = (
            synaptic_operations
            /
            elapsed_time
        )

        print(
            f"Synaptic ops/sec     : "
            f"{synops_per_second:,.2f}"
        )

    # --------------------------------------------------------
    # SPARSITY
    # --------------------------------------------------------

    print("\n--- SPARSITY ---")

    print(
        f"Activity             : "
        f"{activity_ratio * 100:.4f}%"
    )

    print(
        f"Sparsity             : "
        f"{sparsity * 100:.4f}%"
    )

    # --------------------------------------------------------
    # PC RESOURCE USAGE
    # --------------------------------------------------------

    print("\n--- PC RESOURCE USAGE ---")

    print(
        f"CPU time             : "
        f"{cpu_time:.6f} s"
    )

    print(
        f"Process memory       : "
        f"{memory_used_mb:.2f} MB"
    )

    # --------------------------------------------------------
    # ENERGY WARNING
    # --------------------------------------------------------

    print("\n--- ENERGY ---")

    print(
        "PC CPU power         : NOT measured"
    )

    print(
        "Loihi power          : NOT measured"
    )

    print(
        "Loihi energy         : NOT measured"
    )

    print(
        "Reason               : "
        "This is a CPU simulation."
    )

    # --------------------------------------------------------
    # FUTURE ENERGY MODEL
    # --------------------------------------------------------

    print("\n--- FUTURE LOIHI MODEL ---")

    print(
        "E_total = "
        "E_neuron + "
        "E_synapse + "
        "E_NoC + "
        "E_memory + "
        "E_static"
    )

    # ========================================================
    # CLEANUP
    # ========================================================

    input_process.stop()

    print("\n")

    print("=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)


# ============================================================
# WINDOWS ENTRY POINT
# ============================================================

if __name__ == "__main__":

    freeze_support()

    main()
