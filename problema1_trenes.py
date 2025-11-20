import numpy as np
import matplotlib.pyplot as plt
from aco import ACO
from pso import PSO
from levy_de import LevyDE

# Definir función objetivo del Problema 1
def gear_train_objective(x):
    x1, x2, x3, x4 = x
    ratio = (x3 * x2) / (x1 * x4)
    target = 1.0 / 6.931
    return (target - ratio) ** 2

# Límites del problema
bounds = [(12, 60), (12, 60), (12, 60), (12, 60)]

def plot_convergence(results, filename='problema1_convergencia.png'):
    plt.figure(figsize=(12, 7))
    
    colors = {'ACO': 'blue', 'PSO': 'green', 'Levy+DE': 'red'}
    
    for algo_name, result in results.items():
        plt.plot(result['convergence_history'], 
                label=algo_name, 
                color=colors[algo_name],
                linewidth=2)
    
    plt.xlabel('Iteración', fontsize=14)
    plt.ylabel('Mejor Fitness', fontsize=14)
    plt.title('Problema 1: Diseño de Trenes de Engranajes - Convergencia', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {filename}")

def run_single_experiment(algo_class, algo_name, seed):
    print(f"\n  Ejecutando {algo_name} (semilla {seed})...")
    
    if algo_name == 'ACO':
        optimizer = algo_class(
            objective_func=gear_train_objective,
            bounds=bounds,
            n_ants=20,
            n_iterations=50,
            alpha=1.0,
            beta=2.0,
            evaporation_rate=0.5
        )
    elif algo_name == 'PSO':
        optimizer = algo_class(
            objective_func=gear_train_objective,
            bounds=bounds,
            n_particles=20,
            n_iterations=50,
            w=0.7,
            c1=1.5,
            c2=1.5
        )
    else:  # Levy+DE
        optimizer = algo_class(
            objective_func=gear_train_objective,
            bounds=bounds,
            pop_size=30,
            n_iterations=50,
            F=0.8,
            CR=0.9,
            beta=1.5
        )
    
    result = optimizer.optimize(seed=seed)
    return result

def main():
    print("="*100)
    print("PROBLEMA 1: DISEÑO DE TRENES DE CUATRO ENGRANAJES")
    print("="*100)
    print("\nObjetivo: min J(x) = (1/6.931 - (x3*x2)/(x1*x4))²")
    print("Restricciones: 12 ≤ xi ≤ 60, i = 1,2,3,4")
    print("\nAlgoritmos: ACO, PSO, Levy+DE")
    print("Semillas: 1, 2, 3, 4, 5")
    
    algorithms = [
        (ACO, 'ACO'),
        (PSO, 'PSO'),
        (LevyDE, 'Levy+DE')
    ]
    
    seeds = [1, 2, 3, 4, 5]
    
    # Almacenar todos los resultados
    all_results = {}
    
    for algo_class, algo_name in algorithms:
        print(f"\n{'='*100}")
        print(f"EJECUTANDO {algo_name}")
        print(f"{'='*100}")
        
        results_list = []
        
        for seed in seeds:
            result = run_single_experiment(algo_class, algo_name, seed)
            results_list.append(result)
        
        all_results[algo_name] = results_list
    
    # Calcular estadísticas
    print("\n" + "="*100)
    print("RESULTADOS FINALES")
    print("="*100)
    print(f"\n{'Algoritmo':<15} {'Mejor':<20} {'Promedio':<20} {'Desv. Std':<20} {'Tiempo Prom (s)':<18}")
    print("-"*100)
    
    best_solutions = {}
    
    for algo_name, results_list in all_results.items():
        fitness_values = [r['best_fitness'] for r in results_list]
        time_values = [r['execution_time'] for r in results_list]
        
        best_fitness = np.min(fitness_values)
        mean_fitness = np.mean(fitness_values)
        std_fitness = np.std(fitness_values)
        mean_time = np.mean(time_values)
        
        # Guardar mejor solución para mostrar
        best_idx = np.argmin(fitness_values)
        best_solutions[algo_name] = results_list[best_idx]
        
        # Formato con notación científica si es muy pequeño
        best_str = f"{best_fitness:.2e}" if best_fitness < 1e-6 else f"{best_fitness:.8f}"
        mean_str = f"{mean_fitness:.2e}" if mean_fitness < 1e-6 else f"{mean_fitness:.8f}"
        std_str = f"{std_fitness:.2e}" if std_fitness < 1e-6 else f"{std_fitness:.8f}"
        
        print(f"{algo_name:<15} {best_str:<20} {mean_str:<20} {std_str:<20} {mean_time:<18.4f}")
    
    # Mostrar mejores soluciones
    print("\n" + "="*100)
    print("MEJORES SOLUCIONES ENCONTRADAS")
    print("="*100)
    
    target_ratio = 1.0 / 6.931
    
    for algo_name, result in best_solutions.items():
        x = result['best_solution']
        fitness = result['best_fitness']
        
        print(f"\n{algo_name}:")
        # Mostrar fitness en notación científica si es muy pequeño
        if fitness < 1e-6:
            print(f"  Fitness: {fitness:.2e}")
        else:
            print(f"  Fitness: {fitness:.10f}")
        
        print(f"  Variables: x1={x[0]:.4f}, x2={x[1]:.4f}, x3={x[2]:.4f}, x4={x[3]:.4f}")
        print(f"  Dientes (redondeados): A={round(x[0])}, B={round(x[1])}, C={round(x[2])}, D={round(x[3])}")
        
        ratio = (x[2] * x[1]) / (x[0] * x[3])
        error = abs(ratio - target_ratio)
        error_percent = (error / target_ratio) * 100
        
        print(f"  Relación obtenida: {ratio:.10f}")
        print(f"  Relación objetivo: {target_ratio:.10f}")
        
        # Mostrar error en notación científica si es muy pequeño
        if error < 1e-6:
            print(f"  Error absoluto: {error:.2e}")
        else:
            print(f"  Error absoluto: {error:.10f}")
        
        if error_percent < 1e-4:
            print(f"  Error relativo: {error_percent:.2e}%")
        else:
            print(f"  Error relativo: {error_percent:.6f}%")
    
    # Generar gráfica de convergencia con un experimento
    print("\n" + "="*100)
    print("GENERANDO GRÁFICA DE CONVERGENCIA")
    print("="*100)
    
    convergence_results = {}
    for algo_class, algo_name in algorithms:
        print(f"\nEjecutando {algo_name} para gráfica...")
        result = run_single_experiment(algo_class, algo_name, seed=1)
        convergence_results[algo_name] = result
    
    plot_convergence(convergence_results)
    
    print("\n" + "="*100)
    print("EXPERIMENTO COMPLETADO")
    print("="*100)

if __name__ == "__main__":
    main()
