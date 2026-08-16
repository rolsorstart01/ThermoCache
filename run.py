#!/usr/bin/env python3
"""
ThermaCache AI - Run Scripts

Usage:
    python run.py [command] [options]

Commands:
    verify          - Verify project structure and imports
    sim             - Run simulation mode (no GPU required)
    scheduler       - Start the Rust scheduler service
    telemetry       - Start the telemetry collector
    dashboard       - Start the web dashboard
    benchmark       - Run benchmarks
    docker-up       - Start all services with docker-compose
    docker-down     - Stop all docker services
"""

import argparse
import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def run_verify():
    """Verify project structure."""
    print("Running verification...")
    result = subprocess.run([sys.executable, "verify_structure.py"], cwd=PROJECT_ROOT)
    return result.returncode


def run_simulation(args):
    """Run simulation mode."""
    print("Starting simulation mode...")
    env = os.environ.copy()
    env["THERMACACHE_SIMULATION__ENABLED"] = "true"
    env["THERMACACHE_SIMULATION__GPU_COUNT"] = str(args.gpus)
    env["THERMACACHE_SIMULATION__GPU_MODEL"] = args.model

    cmd = [sys.executable, "-m", "thermacache_python.simulation.runner"]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    return result.returncode


def run_scheduler(args):
    """Start the Rust scheduler."""
    print("Starting Rust scheduler...")
    cmd = ["cargo", "run", "--release", "--bin", "thermacache-scheduler"]
    result = subprocess.run(cmd, cwd=os.path.join(PROJECT_ROOT, "thermacache-scheduler"))
    return result.returncode


def run_telemetry(args):
    """Start the telemetry collector."""
    print("Starting telemetry collector...")
    env = os.environ.copy()
    env["THERMACACHE_TELEMETRY__COLLECTION_INTERVAL_MS"] = str(args.interval)
    env["THERMACACHE_TELEMETRY__SCHEDULER_ENDPOINT"] = args.scheduler

    cmd = [sys.executable, "-m", "thermacache_python.telemetry.collector"]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    return result.returncode


def run_dashboard(args):
    """Start the web dashboard."""
    print("Starting web dashboard...")
    env = os.environ.copy()
    env["THERMACACHE_DASHBOARD__SCHEDULER_ENDPOINT"] = args.scheduler
    env["THERMACACHE_DASHBOARD__PORT"] = str(args.port)

    cmd = [sys.executable, "-m", "thermacache_python.dashboard.app"]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    return result.returncode


def run_benchmark(args):
    """Run benchmarks."""
    print("Running benchmarks...")
    env = os.environ.copy()
    env["THERMACACHE_SIMULATION__ENABLED"] = "true"

    cmd = [
        sys.executable, "-m", "thermacache_python.benchmarks.run_benchmarks",
        "--mode", args.mode,
        "--output", args.output,
    ]
    if args.quick:
        cmd.append("--quick")

    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    return result.returncode


def docker_up(args):
    """Start all services with docker-compose."""
    print("Starting Docker services...")
    cmd = ["docker-compose", "up", "-d"]
    if args.build:
        cmd.append("--build")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode


def docker_down(args):
    """Stop all docker services."""
    print("Stopping Docker services...")
    cmd = ["docker-compose", "down"]
    if args.volumes:
        cmd.append("-v")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="ThermaCache AI - Thermal-Aware Zero-Copy Context Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # verify
    subparsers.add_parser("verify", help="Verify project structure")

    # sim
    sim_parser = subparsers.add_parser("sim", help="Run simulation mode")
    sim_parser.add_argument("--gpus", type=int, default=4, help="Number of simulated GPUs")
    sim_parser.add_argument("--model", type=str, default="A100", help="GPU model to simulate")

    # scheduler
    subparsers.add_parser("scheduler", help="Start Rust scheduler")

    # telemetry
    tel_parser = subparsers.add_parser("telemetry", help="Start telemetry collector")
    tel_parser.add_argument("--interval", type=int, default=100, help="Collection interval (ms)")
    tel_parser.add_argument("--scheduler", type=str, default="http://localhost:50051", help="Scheduler endpoint")

    # dashboard
    dash_parser = subparsers.add_parser("dashboard", help="Start web dashboard")
    dash_parser.add_argument("--port", type=int, default=8081, help="Dashboard port")
    dash_parser.add_argument("--scheduler", type=str, default="http://localhost:50051", help="Scheduler endpoint")

    # benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Run benchmarks")
    bench_parser.add_argument("--mode", choices=["simulation", "hardware"], default="simulation")
    bench_parser.add_argument("--output", type=str, default="results/", help="Output directory")
    bench_parser.add_argument("--quick", action="store_true", help="Run quick benchmark")

    # docker-up
    docker_up_parser = subparsers.add_parser("docker-up", help="Start all services with docker-compose")
    docker_up_parser.add_argument("--build", action="store_true", help="Build images before starting")

    # docker-down
    docker_down_parser = subparsers.add_parser("docker-down", help="Stop all docker services")
    docker_down_parser.add_argument("-v", "--volumes", action="store_true", help="Remove volumes")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    commands = {
        "verify": run_verify,
        "sim": run_simulation,
        "scheduler": run_scheduler,
        "telemetry": run_telemetry,
        "dashboard": run_dashboard,
        "benchmark": run_benchmark,
        "docker-up": docker_up,
        "docker-down": docker_down,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())