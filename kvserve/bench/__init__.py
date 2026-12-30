"""3D Pareto Benchmark Harness (`kvserve bench`), `kvserve doctor`, and Contract Verifier."""

from .doctor import DoctorReport, format_doctor_table, run_doctor
from .pareto import (
    ParetoPoint,
    compute_pareto_frontier_3d,
    render_pareto_figures,
    run_pareto_benchmark,
)
from .verifier import VerificationReport, verify_codec

__all__ = [
    "DoctorReport",
    "ParetoPoint",
    "VerificationReport",
    "compute_pareto_frontier_3d",
    "format_doctor_table",
    "render_pareto_figures",
    "run_doctor",
    "run_pareto_benchmark",
    "verify_codec",
]
