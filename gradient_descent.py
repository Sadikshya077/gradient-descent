import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

class GradientDescent:
    def __init__(self, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.history = []
        
    def quadratic_function(self, x, y):
        """Simple quadratic function: f(x,y) = x^2 + y^2"""
        return x**2 + y**2
    
    def quadratic_gradient(self, x, y):
        """Gradient of quadratic function: ∇f = [2x, 2y]"""
        return np.array([2*x, 2*y])
    
    def rosenbrock_function(self, x, y):
        """Rosenbrock function: f(x,y) = (a-x)^2 + b(y-x^2)^2"""
        a, b = 1, 100
        return (a - x)**2 + b * (y - x**2)**2
    
    def rosenbrock_gradient(self, x, y):
        """Gradient of Rosenbrock function"""
        a, b = 1, 100
        dx = -2 * (a - x) - 4 * b * x * (y - x**2)
        dy = 2 * b * (y - x**2)
        return np.array([dx, dy])
    
    def optimize(self, func, grad_func, start_point, function_name="quadratic"):
        """Run gradient descent optimization"""
        point = np.array(start_point, dtype=float)
        self.history = [point.copy()]
        
        for i in range(self.max_iterations):
            gradient = grad_func(point[0], point[1])
            
            # Check for convergence
            if np.linalg.norm(gradient) < self.tolerance:
                print(f"Converged after {i} iterations")
                break
            
            # Update position
            point = point - self.learning_rate * gradient
            self.history.append(point.copy())
            
            if i % 100 == 0:
                print(f"Iteration {i}: f({point[0]:.4f}, {point[1]:.4f}) = {func(point[0], point[1]):.6f}")
        
        return point
    
    def visualize_2d(self, func, grad_func, start_point, function_name="quadratic"):
        """Create 2D contour plot with gradient descent path"""
        # Run optimization
        final_point = self.optimize(func, grad_func, start_point, function_name)
        history = np.array(self.history)
        
        # Create contour plot
        x_range = np.linspace(-3, 3, 100)
        y_range = np.linspace(-3, 3, 100)
        X, Y = np.meshgrid(x_range, y_range)
        Z = func(X, Y)
        
        plt.figure(figsize=(12, 5))
        
        # Contour plot
        plt.subplot(1, 2, 1)
        contour = plt.contour(X, Y, Z, levels=20, alpha=0.6)
        plt.colorbar(contour, label='Function Value')
        
        # Plot gradient descent path
        plt.plot(history[:, 0], history[:, 1], 'ro-', markersize=4, linewidth=2, label='Gradient Descent Path')
        plt.plot(history[0, 0], history[0, 1], 'go', markersize=8, label='Start Point')
        plt.plot(history[-1, 0], history[-1, 1], 'r*', markersize=12, label='Final Point')
        
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title(f'Gradient Descent on {function_name.capitalize()} Function')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Function value over iterations
        plt.subplot(1, 2, 2)
        values = [func(point[0], point[1]) for point in history]
        plt.plot(values, 'b-', linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Function Value')
        plt.title('Function Value vs Iterations')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return final_point
    
    def visualize_3d(self, func, grad_func, start_point, function_name="quadratic"):
        """Create 3D surface plot with gradient descent path"""
        # Run optimization
        final_point = self.optimize(func, grad_func, start_point, function_name)
        history = np.array(self.history)
        
        # Create 3D surface
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        x_range = np.linspace(-3, 3, 50)
        y_range = np.linspace(-3, 3, 50)
        X, Y = np.meshgrid(x_range, y_range)
        Z = func(X, Y)
        
        # Plot surface
        ax.plot_surface(X, Y, Z, alpha=0.3, cmap='viridis')
        
        # Plot gradient descent path
        z_history = [func(point[0], point[1]) for point in history]
        ax.plot(history[:, 0], history[:, 1], z_history, 'ro-', markersize=4, linewidth=2, label='Gradient Descent Path')
        ax.plot(history[0, 0], history[0, 1], z_history[0], 'go', markersize=8, label='Start Point')
        ax.plot(history[-1, 0], history[-1, 1], z_history[-1], 'r*', markersize=12, label='Final Point')
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('f(x,y)')
        ax.set_title(f'3D Gradient Descent on {function_name.capitalize()} Function')
        ax.legend()
        
        plt.show()
        
        return final_point
    
    def animate_gradient_descent(self, func, grad_func, start_point, function_name="quadratic"):
        """Create animated visualization of gradient descent"""
        # Run optimization first to get history
        final_point = self.optimize(func, grad_func, start_point, function_name)
        history = np.array(self.history)
        
        # Create contour plot
        x_range = np.linspace(-3, 3, 100)
        y_range = np.linspace(-3, 3, 100)
        X, Y = np.meshgrid(x_range, y_range)
        Z = func(X, Y)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Setup contour plot
        contour = ax1.contour(X, Y, Z, levels=20, alpha=0.6)
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_title(f'Animated Gradient Descent on {function_name.capitalize()} Function')
        ax1.grid(True, alpha=0.3)
        
        # Setup function value plot
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Function Value')
        ax2.set_title('Function Value vs Iterations')
        ax2.grid(True, alpha=0.3)
        
        # Initialize plot elements
        path_line, = ax1.plot([], [], 'ro-', markersize=4, linewidth=2)
        current_point, = ax1.plot([], [], 'r*', markersize=12)
        value_line, = ax2.plot([], [], 'b-', linewidth=2)
        
        def init():
            path_line.set_data([], [])
            current_point.set_data([], [])
            value_line.set_data([], [])
            return path_line, current_point, value_line
        
        def animate(frame):
            # Update path
            path_line.set_data(history[:frame+1, 0], history[:frame+1, 1])
            current_point.set_data([history[frame, 0]], [history[frame, 1]])
            
            # Update function value plot
            values = [func(point[0], point[1]) for point in history[:frame+1]]
            value_line.set_data(range(len(values)), values)
            
            # Adjust axes limits
            if frame > 0:
                ax2.set_xlim(0, max(10, frame + 1))
                ax2.set_ylim(0, max(values) * 1.1)
            
            return path_line, current_point, value_line
        
        anim = FuncAnimation(fig, animate, init_func=init, frames=len(history), 
                           interval=50, blit=True, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        return final_point

def main():
    """Main function to demonstrate gradient descent"""
    print("Gradient Descent Visualization")
    print("=" * 40)
    
    # Create gradient descent optimizer
    gd = GradientDescent(learning_rate=0.01, max_iterations=1000)
    
    # Test on quadratic function
    print("\n1. Testing on Quadratic Function: f(x,y) = x² + y²")
    print("Starting point: (2.5, 2.5)")
    
    start_point = [2.5, 2.5]
    
    # 2D visualization
    gd.visualize_2d(gd.quadratic_function, gd.quadratic_gradient, start_point, "quadratic")
    
    # 3D visualization
    gd.visualize_3d(gd.quadratic_function, gd.quadratic_gradient, start_point, "quadratic")
    
    # Animated visualization
    gd.animate_gradient_descent(gd.quadratic_function, gd.quadratic_gradient, start_point, "quadratic")

if __name__ == "__main__":
    main()
