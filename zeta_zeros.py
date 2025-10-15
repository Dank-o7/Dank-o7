#!/usr/bin/env python3
"""
Approximate nontrivial zeros of the Riemann zeta function on the critical line.

This script searches for sign changes of the real-valued Hardy Z-function
    Z(t) = exp(i * theta(t)) * zeta(1/2 + i t)
where theta(t) is the Riemann–Siegel theta function, and refines each bracketed
root using a robust bisection method. Results are reasonably accurate with
moderate precision and step sizes, suitable for exploration and visualization.

Dependencies:
- mpmath (arbitrary-precision floating-point arithmetic)

Usage examples:
  python zeta_zeros.py --num-zeros 5 --dps 80
  python zeta_zeros.py -n 10 --t-start 0 --t-step 0.05 --dps 60
  python zeta_zeros.py -n 3 --t-max 30 --dps 70

Notes:
- The first few zeros t ≈ 14.134725, 21.022039, 25.010858, ...
- Increase --dps and/or decrease --t-step for better accuracy (slower).
- For higher zeros, consider reducing step size adaptively near sign changes.
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, List, Optional

try:
    from mpmath import mp
except Exception as exc:  # pragma: no cover - helpful error message for missing dependency
    raise SystemExit(
        "This script requires the 'mpmath' package. Install it via:\n"
        "  pip install mpmath"
    ) from exc


def set_precision(num_decimal_places: int) -> None:
    """Configure mpmath decimal precision."""
    if num_decimal_places <= 0:
        num_decimal_places = 50
    mp.dps = int(num_decimal_places)
    mp.pretty = False


def compute_riemann_siegel_theta(t: mp.mpf) -> mp.mpf:
    """Riemann–Siegel theta function: θ(t) = Im(log Γ(1/4 + i t / 2)) − (t/2) log π."""
    return mp.im(mp.loggamma(mp.mpf('0.25') + (mp.mpf('0.5') * mp.j * t))) - (t * mp.log(mp.pi) / 2)


def hardy_z_function(t: mp.mpf) -> mp.mpf:
    """Hardy Z-function evaluated at t (returns a real-valued mp.mpf)."""
    theta_t = compute_riemann_siegel_theta(t)
    zeta_value = mp.zeta(mp.mpf('0.5') + mp.j * t)
    z_value = mp.exp(mp.j * theta_t) * zeta_value
    # Z(t) is real for real t by definition; take real part to guard against numerical noise
    return mp.re(z_value)


def bisect_root(
    function_to_zero: Callable[[mp.mpf], mp.mpf],
    left_endpoint: mp.mpf,
    right_endpoint: mp.mpf,
    absolute_tolerance: mp.mpf,
    relative_tolerance: mp.mpf,
    maximum_iterations: int,
) -> mp.mpf:
    """Find a root in [left_endpoint, right_endpoint] where a sign change exists using bisection."""
    f_left = function_to_zero(left_endpoint)
    f_right = function_to_zero(right_endpoint)
    if f_left == 0:
        return left_endpoint
    if f_right == 0:
        return right_endpoint
    if f_left * f_right > 0:
        raise ValueError("bisect_root requires a sign change across the interval.")

    a = mp.mpf(left_endpoint)
    b = mp.mpf(right_endpoint)

    for _ in range(int(maximum_iterations)):
        midpoint = (a + b) / 2
        f_mid = function_to_zero(midpoint)

        # Convergence checks: interval width and function value
        width = b - a
        if abs(width) <= max(absolute_tolerance, relative_tolerance * max(abs(a), abs(b), mp.one)):
            return midpoint
        if abs(f_mid) <= absolute_tolerance:
            return midpoint

        # Standard bisection update
        if f_left * f_mid <= 0:
            b = midpoint
            f_right = f_mid
        else:
            a = midpoint
            f_left = f_mid

    # Return the best midpoint after maximum iterations
    return (a + b) / 2


def search_zeros_on_critical_line(
    number_of_zeros: int,
    t_start: mp.mpf,
    t_step: mp.mpf,
    t_max: Optional[mp.mpf],
    absolute_tolerance: mp.mpf,
    relative_tolerance: mp.mpf,
    maximum_bisection_iterations: int,
    near_zero_threshold: mp.mpf,
) -> List[mp.mpf]:
    """Scan for sign changes of Z(t) and refine each zero by bisection."""
    zeros: List[mp.mpf] = []

    t_left = mp.mpf(t_start)
    value_left = hardy_z_function(t_left)

    # If we happen to start exactly at or extremely near a zero, nudge slightly
    if abs(value_left) < near_zero_threshold:
        t_left += mp.mpf('1e-6')
        value_left = hardy_z_function(t_left)

    while len(zeros) < int(number_of_zeros):
        t_right = t_left + t_step
        if t_max is not None and t_right > t_max:
            raise RuntimeError(
                f"Reached t_max={t_max} before finding {number_of_zeros} zeros; found {len(zeros)}.\n"
                "Try increasing --t-max, reducing --t-step, or increasing --dps."
            )

        value_right = hardy_z_function(t_right)

        # If either endpoint is numerically extremely small, try to refine locally
        if abs(value_left) < near_zero_threshold:
            # Bracket a tiny interval around t_left for refinement
            tiny = mp.mpf('1e-6')
            try:
                root_candidate = bisect_root(
                    hardy_z_function,
                    t_left - tiny,
                    t_left + tiny,
                    absolute_tolerance,
                    relative_tolerance,
                    maximum_bisection_iterations,
                )
                zeros.append(root_candidate)
            except Exception:
                # Fall through; proceed with the usual sign-change check
                pass

        # Detect a sign change and refine
        if value_left * value_right < 0:
            refined_root = bisect_root(
                hardy_z_function,
                t_left,
                t_right,
                absolute_tolerance,
                relative_tolerance,
                maximum_bisection_iterations,
            )
            zeros.append(refined_root)

            # After locating a root, restart the left endpoint just beyond the root
            t_left = refined_root + t_step
            value_left = hardy_z_function(t_left)
            continue

        # Advance the scan window
        t_left = t_right
        value_left = value_right

    return zeros


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-n', '--num-zeros', type=int, default=10, help='Number of zeros to find (default: 10)')
    parser.add_argument('--t-start', type=float, default=0.0, help='Starting t value (default: 0.0)')
    parser.add_argument('--t-step', type=float, default=0.05, help='Scan step size in t (default: 0.05)')
    parser.add_argument('--t-max', type=float, default=None, help='Maximum t to scan (default: unlimited)')
    parser.add_argument('--dps', type=int, default=60, help='Decimal precision for mpmath (default: 60)')
    parser.add_argument('--atol', type=str, default='1e-12', help='Absolute tolerance for bisection (default: 1e-12)')
    parser.add_argument('--rtol', type=str, default='1e-12', help='Relative tolerance for bisection (default: 1e-12)')
    parser.add_argument('--max-iter', type=int, default=200, help='Max bisection iterations (default: 200)')
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_arguments(argv)

    set_precision(args.dps)

    # Convert numeric parameters to high-precision types
    t_start = mp.mpf(str(args.t_start))
    t_step = mp.mpf(str(args.t_step))
    t_max = mp.mpf(str(args.t_max)) if args.t_max is not None else None
    absolute_tolerance = mp.mpf(args.atol)
    relative_tolerance = mp.mpf(args.rtol)

    # Heuristic threshold to treat tiny |Z(t)| as near-zero based on precision
    near_zero_threshold = mp.mpf(10) ** (-(max(12, mp.dps // 2)))

    try:
        zeros = search_zeros_on_critical_line(
            number_of_zeros=args.num_zeros,
            t_start=t_start,
            t_step=t_step,
            t_max=t_max,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            maximum_bisection_iterations=args.max_iter,
            near_zero_threshold=near_zero_threshold,
        )
    except Exception as exc:
        print(f"Error while searching for zeros: {exc}", file=sys.stderr)
        return 2

    print(f"Found {len(zeros)} approximate zeros on the critical line (precision dps={mp.dps}).")
    print("Index    t (imag part)                |zeta(1/2 + i t)|")
    for index, t_value in enumerate(zeros, start=1):
        zeta_at_root = mp.zeta(mp.mpf('0.5') + mp.j * t_value)
        magnitude = abs(zeta_at_root)
        t_str = mp.nstr(t_value, 25)
        mag_str = mp.nstr(magnitude, 5)
        print(f"{index:>5}    {t_str}    {mag_str}")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
