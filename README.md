# Gradient Descent Visualization Project

A comprehensive visualization project demonstrating how gradient descent optimization works on different mathematical functions.

## Features

- **Interactive Visualizations**: 2D contour plots, 3D surface plots, and animated gradient descent paths
- **Multiple Test Functions**: Simple quadratic and Rosenbrock functions
- **Real-time Animation**: Watch the optimization process step by step
- **Educational Output**: Console logs showing iteration progress and convergence

## Installation

1. Clone or download this project
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the main script to see all visualizations:

```bash
python gradient_descent.py
```

The script will demonstrate gradient descent on:
1. **Quadratic Function**: f(x,y) = x² + y² (simple convex function)
2. **Rosenbrock Function**: A more complex optimization problem

## What You'll See

### 2D Contour Plots
- Contour lines showing function values
- Red path showing gradient descent journey
- Green dot: starting point
- Red star: final optimized point

### 3D Surface Plots
- 3D surface representation of the function
- Gradient descent path in 3D space
- Clear visualization of how the algorithm descends toward the minimum

### Animated Visualization
- Step-by-step animation of the optimization process
- Real-time function value plot
- Watch how the algorithm converges to the minimum

## Understanding Gradient Descent

Gradient descent is an iterative optimization algorithm that:
1. Calculates the gradient (direction of steepest ascent)
2. Moves in the opposite direction (steepest descent)
3. Updates position using: `new_position = old_position - learning_rate * gradient`
4. Repeats until convergence or maximum iterations

## Customization

You can easily modify the code to:
- Change learning rates
- Try different starting points
- Add new test functions
- Adjust visualization parameters

## Key Parameters

- `learning_rate`: Step size for each iteration (try 0.001 to 0.1)
- `max_iterations`: Maximum number of optimization steps
- `tolerance`: Convergence threshold for gradient magnitude

## Learning Outcomes

This project helps you understand:
- How gradient descent finds function minima
- The effect of learning rate on convergence
- Why some functions are harder to optimize than others
- The concept of local vs global minima

Happy learning! 🚀
