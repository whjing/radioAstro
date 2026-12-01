#!/usr/bin/env python
import argparse
import sys
from sympy import symbols, Eq, solve

def float_or_none(value):
    """
    Custom type conversion function to handle 'nan' values.
    """
    if value.lower() == "nan":
        return None
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: '{value}'. Must be a float or 'nan'.")

def calculate_missing_value(s2=None, s1=None, freq2=None, freq1=None, alpha=None):
    """
    Calculate the missing value in the spectral index equation:
    S2 / S1 = (freq2 / freq1) ** alpha

    Parameters:
        s2 (float): Flux density at freq2.
        s1 (float): Flux density at freq1.
        freq2 (float): Higher frequency.
        freq1 (float): Lower frequency.
        alpha (float): Spectral index.

    Returns:
        float: The calculated missing value.
        str: Error message if calculation fails.
    """
    # Define symbols
    s2_sym, s1_sym, freq2_sym, freq1_sym, alpha_sym = symbols('s2 s1 freq2 freq1 alpha')
    
    # Map input values to their corresponding symbols
    inputs = {
        s2_sym: s2,
        s1_sym: s1,
        freq2_sym: freq2,
        freq1_sym: freq1,
        alpha_sym: alpha
    }

    # Identify knowns and the unknown target
    known_values = {sym: val for sym, val in inputs.items() if val is not None}
    missing_vars = [sym for sym, val in inputs.items() if val is None]

    if len(missing_vars) == 0:
        return "All values provided; no missing variable to solve for."
    if len(missing_vars) > 1:
        return f"Too many missing values ({len(missing_vars)}). Please provide all but one."

    target_var = missing_vars[0]

    # Create the equation: s2 / s1 = (freq2 / freq1) ** alpha
    # Note: We substitute known values immediately to simplify the equation for the solver
    equation = Eq(s2_sym / s1_sym, (freq2_sym / freq1_sym) ** alpha_sym)
    equation_sub = equation.subs(known_values)

    try:
        # Solve the equation for the target variable
        solution = solve(equation_sub, target_var)
        
        if not solution:
            return "No solution found for the given inputs."
        
        # solve returns a list of solutions. For spectral index scaling, 
        # we generally expect a single real solution.
        result = solution[0]
        
        # Convert sympy float/object to python float for clean output
        return float(result)

    except Exception as e:
        return f"Error during calculation: {e}"

def cli():
    """Command-line interface"""
    parser = argparse.ArgumentParser(
        description="Calculate missing parameter in Spectral Index relation: S2/S1 = (freq2/freq1)^alpha",
        formatter_class=argparse.RawTextHelpFormatter
    )
    # give usage examples in the help message
    parser.epilog = """Usage Examples:
    Calculate alpha:
    python spec_flux.py 1.4 3.0 2.5 1.0 nan
    """
    
    parser.add_argument(
        "freq1",
        metavar="freq1",
        type=float_or_none,
        help="Lower frequency (e.g., 1.4). Input 'nan' if unknown.",
    )

    parser.add_argument(
        "freq2",
        metavar="freq2",  
        type=float_or_none,
        help="Higher frequency (e.g., 3.0). Input 'nan' if unknown.",
    )

    parser.add_argument(
        "s1",
        metavar="s1",
        type=float_or_none,
        help="Flux density at freq1. Input 'nan' if unknown.",
    )

    parser.add_argument(
        "s2",
        metavar="s2",
        type=float_or_none,
        help="Flux density at freq2. Input 'nan' if unknown.",
    )

    parser.add_argument(
        "alpha",
        metavar="alpha",
        type=float_or_none,
        help="Spectral index alpha (S ~ v^alpha). Input 'nan' if unknown.",
    )
    
    args = parser.parse_args()

    # Calculate result
    result = calculate_missing_value(
        s2=args.s2, 
        s1=args.s1, 
        freq2=args.freq2, 
        freq1=args.freq1, 
        alpha=args.alpha
    )
    
    if isinstance(result, str):
        parser.error(result)
    print(f"Calculated Result: {result}")

if __name__ == "__main__":
    cli()
